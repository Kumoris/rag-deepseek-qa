from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from app.core.exceptions import AppError


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS conversations (
    conversation_id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    message_count INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS messages (
    message_id TEXT PRIMARY KEY,
    conversation_id TEXT NOT NULL,
    sequence INTEGER NOT NULL,
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content TEXT NOT NULL,
    metadata_json TEXT,
    created_at TEXT NOT NULL,
    FOREIGN KEY (conversation_id)
        REFERENCES conversations(conversation_id)
        ON DELETE CASCADE,
    UNIQUE(conversation_id, sequence)
);

CREATE INDEX IF NOT EXISTS idx_messages_conversation_sequence
    ON messages(conversation_id, sequence);

CREATE INDEX IF NOT EXISTS idx_conversations_updated_at
    ON conversations(updated_at);
"""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


class ConversationRepository:
    # ponytail: SQLite is the single-machine store; use PostgreSQL when write concurrency demands it.
    def __init__(self, db_path: Path):
        self.db_path = db_path

    def connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=5.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def init_db(self) -> None:
        try:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            with self.connect() as conn:
                conn.execute("PRAGMA journal_mode = WAL")
                conn.executescript(SCHEMA_SQL)
        except (OSError, sqlite3.Error) as exc:
            raise AppError(
                "Failed to initialize conversation database.",
                500,
                "CONVERSATION_DB_INIT_FAILED",
            ) from exc

    def create_conversation(self, title: str) -> dict[str, Any]:
        conversation_id = str(uuid4())
        now = utc_now()
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO conversations
                    (conversation_id, title, created_at, updated_at, message_count)
                VALUES (?, ?, ?, ?, 0)
                """,
                (conversation_id, title, now, now),
            )
        return {
            "conversation_id": conversation_id,
            "title": title,
            "created_at": now,
            "updated_at": now,
            "message_count": 0,
        }

    def list_conversations(self, limit: int, offset: int) -> tuple[list[dict[str, Any]], int]:
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT conversation_id, title, created_at, updated_at, message_count
                FROM conversations
                ORDER BY updated_at DESC
                LIMIT ? OFFSET ?
                """,
                (limit, offset),
            ).fetchall()
            total = conn.execute("SELECT COUNT(*) FROM conversations").fetchone()[0]
        return [dict(row) for row in rows], int(total)

    def get_conversation(self, conversation_id: str) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute(
                """
                SELECT conversation_id, title, created_at, updated_at, message_count
                FROM conversations
                WHERE conversation_id = ?
                """,
                (conversation_id,),
            ).fetchone()
        return dict(row) if row else None

    def delete_conversation(self, conversation_id: str) -> bool:
        with self.connect() as conn:
            cursor = conn.execute(
                "DELETE FROM conversations WHERE conversation_id = ?",
                (conversation_id,),
            )
        return cursor.rowcount == 1

    def list_messages(
        self,
        conversation_id: str,
        limit: int,
        offset: int,
    ) -> tuple[list[dict[str, Any]], int]:
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT message_id, conversation_id, sequence, role, content,
                       metadata_json, created_at
                FROM messages
                WHERE conversation_id = ?
                ORDER BY sequence ASC
                LIMIT ? OFFSET ?
                """,
                (conversation_id, limit, offset),
            ).fetchall()
            total = conn.execute(
                "SELECT COUNT(*) FROM messages WHERE conversation_id = ?",
                (conversation_id,),
            ).fetchone()[0]
        return [dict(row) for row in rows], int(total)

    def get_recent_messages_for_history(
        self,
        conversation_id: str,
        max_messages: int,
    ) -> list[dict[str, str]]:
        if max_messages <= 0:
            return []
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT role, content
                FROM (
                    SELECT sequence, role, content
                    FROM messages
                    WHERE conversation_id = ?
                    ORDER BY sequence DESC
                    LIMIT ?
                )
                ORDER BY sequence ASC
                """,
                (conversation_id, max_messages),
            ).fetchall()
        return [{"role": row["role"], "content": row["content"]} for row in rows]

    def append_rag_turn(
        self,
        conversation_id: str,
        user_content: str,
        assistant_content: str,
        user_metadata: dict[str, Any],
        assistant_metadata: dict[str, Any],
    ) -> tuple[str, str]:
        user_message_id = str(uuid4())
        assistant_message_id = str(uuid4())
        now = utc_now()
        user_json = json.dumps(user_metadata, ensure_ascii=False, separators=(",", ":"))
        assistant_json = json.dumps(assistant_metadata, ensure_ascii=False, separators=(",", ":"))

        with self.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            max_sequence = conn.execute(
                """
                SELECT COALESCE(MAX(sequence), 0)
                FROM messages
                WHERE conversation_id = ?
                """,
                (conversation_id,),
            ).fetchone()[0]
            conn.execute(
                """
                INSERT INTO messages
                    (message_id, conversation_id, sequence, role, content,
                     metadata_json, created_at)
                VALUES (?, ?, ?, 'user', ?, ?, ?)
                """,
                (
                    user_message_id,
                    conversation_id,
                    max_sequence + 1,
                    user_content,
                    user_json,
                    now,
                ),
            )
            conn.execute(
                """
                INSERT INTO messages
                    (message_id, conversation_id, sequence, role, content,
                     metadata_json, created_at)
                VALUES (?, ?, ?, 'assistant', ?, ?, ?)
                """,
                (
                    assistant_message_id,
                    conversation_id,
                    max_sequence + 2,
                    assistant_content,
                    assistant_json,
                    now,
                ),
            )
            cursor = conn.execute(
                """
                UPDATE conversations
                SET updated_at = ?, message_count = message_count + 2
                WHERE conversation_id = ?
                """,
                (now, conversation_id),
            )
            if cursor.rowcount != 1:
                raise sqlite3.IntegrityError("conversation missing")

        return user_message_id, assistant_message_id
