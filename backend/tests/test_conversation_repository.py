from __future__ import annotations

import json
import sqlite3

from app.services.conversation_repository import ConversationRepository


def test_init_schema_pragmas_and_no_import_side_effect(tmp_path):
    db_path = tmp_path / "conversation.sqlite3"
    repository = ConversationRepository(db_path)
    assert not db_path.exists()

    repository.init_db()

    assert db_path.exists()
    with repository.connect() as conn:
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall()
        }
        assert {"conversations", "messages"} <= tables
        assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        assert conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1
        assert conn.execute("PRAGMA busy_timeout").fetchone()[0] == 5000


def test_append_turn_is_atomic_and_sequences_are_continuous(tmp_path):
    repository = ConversationRepository(tmp_path / "conversation.sqlite3")
    repository.init_db()
    conversation = repository.create_conversation("RAG")
    conversation_id = conversation["conversation_id"]

    first_ids = repository.append_rag_turn(
        conversation_id,
        "问题一",
        "回答一",
        {"type": "rag_user_question"},
        {"type": "rag_assistant_answer"},
    )
    second_ids = repository.append_rag_turn(
        conversation_id,
        "问题二",
        "回答二",
        {"type": "rag_user_question"},
        {"type": "rag_assistant_answer"},
    )

    rows, total = repository.list_messages(conversation_id, 100, 0)
    assert total == 4
    assert [row["sequence"] for row in rows] == [1, 2, 3, 4]
    assert len(set(first_ids + second_ids)) == 4
    assert repository.get_conversation(conversation_id)["message_count"] == 4


def test_recent_history_and_delete_cascade(tmp_path):
    repository = ConversationRepository(tmp_path / "conversation.sqlite3")
    repository.init_db()
    conversation_id = repository.create_conversation("RAG")["conversation_id"]
    for number in range(3):
        repository.append_rag_turn(
            conversation_id,
            f"q{number}",
            f"a{number}",
            {},
            {},
        )

    history = repository.get_recent_messages_for_history(conversation_id, 3)
    assert history == [
        {"role": "assistant", "content": "a1"},
        {"role": "user", "content": "q2"},
        {"role": "assistant", "content": "a2"},
    ]

    assert repository.delete_conversation(conversation_id) is True
    _, total = repository.list_messages(conversation_id, 100, 0)
    assert total == 0


def test_failed_second_insert_rolls_back_entire_turn(tmp_path):
    repository = ConversationRepository(tmp_path / "conversation.sqlite3")
    repository.init_db()
    conversation_id = repository.create_conversation("RAG")["conversation_id"]

    with repository.connect() as conn:
        conn.execute(
            """
            CREATE TRIGGER fail_assistant BEFORE INSERT ON messages
            WHEN NEW.role = 'assistant'
            BEGIN SELECT RAISE(ABORT, 'stop'); END
            """
        )

    try:
        repository.append_rag_turn(conversation_id, "q", "a", {}, {})
    except sqlite3.IntegrityError:
        pass
    else:
        raise AssertionError("append_rag_turn should fail")

    _, total = repository.list_messages(conversation_id, 100, 0)
    assert total == 0
    assert repository.get_conversation(conversation_id)["message_count"] == 0
