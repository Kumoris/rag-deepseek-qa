from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any
from uuid import UUID

from app.core.config import Settings
from app.core.exceptions import AppError
from app.schemas.conversation import (
    ConversationListResponse,
    ConversationMessage,
    ConversationMessagesResponse,
    ConversationSummary,
    DeleteConversationResponse,
)
from app.schemas.query_condense import ChatHistoryMessage
from app.schemas.rag import RagChatRequest, RagChatResponse
from app.services.conversation_repository import ConversationRepository


DEFAULT_CONVERSATION_TITLE = "新会话"
ALLOWED_USER_METADATA_KEYS = {
    "type",
    "retrieval_top_n",
    "rerank_top_k",
    "use_rerank",
    "use_query_condense",
}
ALLOWED_ASSISTANT_METADATA_KEYS = {
    "type",
    "standalone_query",
    "query_was_rewritten",
    "used_reranker",
    "model",
    "usage",
    "latency_ms",
    "warnings",
    "sources",
}
ALLOWED_SOURCE_KEYS = {
    "source_id",
    "chunk_id",
    "document_id",
    "original_filename",
    "page_number",
    "chunk_index",
    "retrieval_distance",
    "retrieval_rank",
    "rerank_score",
    "rerank_rank",
    "text_preview",
}
ALLOWED_USAGE_KEYS = {"prompt_tokens", "completion_tokens", "total_tokens"}


class ConversationService:
    def __init__(self, settings: Settings, repository: ConversationRepository):
        self.settings = settings
        self.repository = repository
        self._validate_settings()

    def create_conversation(self, title: str | None) -> ConversationSummary:
        resolved_title = title.strip() if isinstance(title, str) else ""
        try:
            row = self.repository.create_conversation(resolved_title or DEFAULT_CONVERSATION_TITLE)
        except (OSError, sqlite3.Error) as exc:
            raise AppError(
                "Failed to create conversation.",
                500,
                "CONVERSATION_CREATE_FAILED",
            ) from exc
        return ConversationSummary(**row)

    def list_conversations(
        self,
        limit: int | None,
        offset: int,
    ) -> ConversationListResponse:
        resolved_limit = (
            limit if limit is not None else self.settings.conversation_list_default_limit
        )
        if not 1 <= resolved_limit <= self.settings.conversation_list_max_limit:
            raise AppError(
                "Conversation list limit is out of range.",
                400,
                "CONVERSATION_LIST_LIMIT_OUT_OF_RANGE",
            )
        try:
            rows, total = self.repository.list_conversations(resolved_limit, offset)
        except (OSError, sqlite3.Error) as exc:
            raise AppError(
                "Failed to list conversations.",
                500,
                "CONVERSATION_LIST_FAILED",
            ) from exc
        return ConversationListResponse(
            conversations=[ConversationSummary(**row) for row in rows],
            limit=resolved_limit,
            offset=offset,
            total=total,
        )

    def get_conversation(self, conversation_id: str) -> ConversationSummary:
        valid_id = self.validate_conversation_id(conversation_id)
        try:
            row = self.repository.get_conversation(valid_id)
        except (OSError, sqlite3.Error) as exc:
            raise AppError(
                "Failed to read conversation.",
                500,
                "CONVERSATION_READ_FAILED",
            ) from exc
        if row is None:
            raise AppError("Conversation not found.", 404, "CONVERSATION_NOT_FOUND")
        return ConversationSummary(**row)

    def delete_conversation(self, conversation_id: str) -> DeleteConversationResponse:
        valid_id = self.validate_conversation_id(conversation_id)
        try:
            deleted = self.repository.delete_conversation(valid_id)
        except (OSError, sqlite3.Error) as exc:
            raise AppError(
                "Failed to delete conversation.",
                500,
                "CONVERSATION_DELETE_FAILED",
            ) from exc
        if not deleted:
            raise AppError("Conversation not found.", 404, "CONVERSATION_NOT_FOUND")
        return DeleteConversationResponse(conversation_id=valid_id, deleted=True)

    def list_messages(
        self,
        conversation_id: str,
        limit: int | None,
        offset: int,
    ) -> ConversationMessagesResponse:
        valid_id = self.validate_conversation_id(conversation_id)
        self.get_conversation(valid_id)
        resolved_limit = (
            limit
            if limit is not None
            else self.settings.conversation_messages_default_limit
        )
        if not 1 <= resolved_limit <= self.settings.conversation_messages_max_limit:
            raise AppError(
                "Conversation messages limit is out of range.",
                400,
                "CONVERSATION_MESSAGES_LIMIT_OUT_OF_RANGE",
            )
        try:
            rows, total = self.repository.list_messages(
                valid_id,
                resolved_limit,
                offset,
            )
        except (OSError, sqlite3.Error) as exc:
            raise AppError(
                "Failed to read conversation messages.",
                500,
                "CONVERSATION_MESSAGES_READ_FAILED",
            ) from exc
        return ConversationMessagesResponse(
            conversation_id=valid_id,
            messages=[self._message_from_row(row) for row in rows],
            limit=resolved_limit,
            offset=offset,
            total=total,
        )

    def get_recent_history(
        self,
        conversation_id: str,
        max_messages: int,
    ) -> list[ChatHistoryMessage]:
        valid_id = self.validate_conversation_id(conversation_id)
        self.get_conversation(valid_id)
        try:
            rows = self.repository.get_recent_messages_for_history(
                valid_id,
                max_messages,
            )
        except (OSError, sqlite3.Error) as exc:
            raise AppError(
                "Failed to read conversation messages.",
                500,
                "CONVERSATION_MESSAGES_READ_FAILED",
            ) from exc
        return [ChatHistoryMessage(**row) for row in rows]

    def save_rag_turn(
        self,
        conversation_id: str,
        request: RagChatRequest,
        response: RagChatResponse,
    ) -> tuple[str, str]:
        valid_id = self.validate_conversation_id(conversation_id)
        user_metadata = self._sanitize_metadata(
            {
                "type": "rag_user_question",
                "retrieval_top_n": response.retrieval_top_n,
                "rerank_top_k": response.rerank_top_k,
                "use_rerank": response.use_rerank,
                "use_query_condense": response.use_query_condense,
            }
        )
        assistant_metadata = self._sanitize_metadata(
            {
                "type": "rag_assistant_answer",
                "standalone_query": response.standalone_query,
                "query_was_rewritten": response.query_was_rewritten,
                "used_reranker": response.used_reranker,
                "model": response.model,
                "usage": response.usage,
                "latency_ms": response.latency_ms,
                "warnings": response.warnings,
                "sources": [source.model_dump() for source in response.sources],
            }
        )
        try:
            return self.repository.append_rag_turn(
                valid_id,
                request.question,
                response.answer,
                user_metadata,
                assistant_metadata,
            )
        except (OSError, TypeError, ValueError, sqlite3.Error) as exc:
            raise AppError(
                "Failed to save conversation turn.",
                500,
                "CONVERSATION_SAVE_FAILED",
            ) from exc

    def validate_conversation_id(self, conversation_id: str) -> str:
        try:
            return str(UUID(conversation_id))
        except (AttributeError, TypeError, ValueError) as exc:
            raise AppError(
                "Conversation ID is invalid.",
                400,
                "CONVERSATION_ID_INVALID",
            ) from exc

    def _validate_settings(self) -> None:
        if not (
            1
            <= self.settings.conversation_list_default_limit
            <= self.settings.conversation_list_max_limit
            <= 100
        ):
            raise AppError(
                "Conversation list settings are out of range.",
                500,
                "CONVERSATION_LIST_LIMIT_OUT_OF_RANGE",
            )
        if not (
            1
            <= self.settings.conversation_messages_default_limit
            <= self.settings.conversation_messages_max_limit
            <= 200
        ):
            raise AppError(
                "Conversation messages settings are out of range.",
                500,
                "CONVERSATION_MESSAGES_LIMIT_OUT_OF_RANGE",
            )

    def _message_from_row(self, row: dict[str, Any]) -> ConversationMessage:
        return ConversationMessage(
            message_id=row["message_id"],
            conversation_id=row["conversation_id"],
            sequence=row["sequence"],
            role=row["role"],
            content=row["content"],
            metadata=self._sanitize_metadata(
                self._parse_metadata(row.get("metadata_json"))
            ),
            created_at=row["created_at"],
        )

    def _parse_metadata(self, raw: Any) -> dict[str, Any]:
        if not isinstance(raw, str):
            return {}
        try:
            value = json.loads(raw)
        except (TypeError, ValueError):
            return {}
        return value if isinstance(value, dict) else {}

    def _sanitize_metadata(self, metadata: dict[str, Any]) -> dict[str, Any]:
        metadata_type = metadata.get("type")
        allowed = (
            ALLOWED_USER_METADATA_KEYS
            if metadata_type == "rag_user_question"
            else ALLOWED_ASSISTANT_METADATA_KEYS
            if metadata_type == "rag_assistant_answer"
            else set()
        )
        clean = {key: metadata[key] for key in allowed if key in metadata}

        usage = clean.get("usage")
        if "usage" in clean:
            clean["usage"] = (
                {key: usage[key] for key in ALLOWED_USAGE_KEYS if key in usage}
                if isinstance(usage, dict)
                else None
            )

        sources = clean.get("sources")
        if "sources" in clean:
            clean["sources"] = (
                [
                    self._sanitize_source(source)
                    for source in sources
                    if isinstance(source, dict)
                ]
                if isinstance(sources, list)
                else []
            )

        try:
            json.dumps(clean, ensure_ascii=False)
        except (TypeError, ValueError):
            return {}
        return clean

    def _sanitize_source(self, source: dict[str, Any]) -> dict[str, Any]:
        clean = {
            key: source[key]
            for key in ALLOWED_SOURCE_KEYS
            if key in source
        }
        filename = clean.get("original_filename")
        if filename is not None:
            clean["original_filename"] = Path(str(filename)).name
        return clean
