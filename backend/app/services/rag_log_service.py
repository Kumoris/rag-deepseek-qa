from __future__ import annotations

import json
import logging
import threading
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from pydantic import ValidationError

from app.core.config import Settings
from app.core.exceptions import AppError
from app.schemas.rag import RagChatResponse
from app.schemas.rag_log import RagLogListResponse, RagLogRecord
from app.schemas.retrieval import EnhancedRetrievalSearchResponse


RAG_LOG_WRITE_FAILED = "RAG_LOG_WRITE_FAILED"
_ALLOWED_USAGE_KEYS = {"prompt_tokens", "completion_tokens", "total_tokens"}
_JSONL_LOCK = threading.Lock()
logger = logging.getLogger(__name__)


class RagLogService:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.path = settings.rag_logs_file
        self._validate_settings()

    def write(
        self,
        response: RagChatResponse,
        retrieval: EnhancedRetrievalSearchResponse,
    ) -> RagLogRecord | None:
        if not self.settings.rag_logs_enabled:
            return None

        record = self._build_record(response, retrieval)
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            line = json.dumps(record.model_dump(), ensure_ascii=False)
            # ponytail: single-process lock; use centralized logs for multi-process writes.
            with _JSONL_LOCK, self.path.open("a", encoding="utf-8") as file:
                file.write(line + "\n")
        except (OSError, TypeError, ValueError) as exc:
            raise AppError(
                "Failed to write RAG log.",
                500,
                RAG_LOG_WRITE_FAILED,
            ) from exc
        return record

    def list_logs(self, limit: int | None, offset: int) -> RagLogListResponse:
        resolved_limit = (
            self.settings.rag_logs_list_default_limit
            if limit is None
            else limit
        )
        if not 1 <= resolved_limit <= self.settings.rag_logs_list_max_limit:
            raise AppError(
                "RAG logs limit is out of range.",
                400,
                "RAG_LOGS_CONFIG_OUT_OF_RANGE",
            )
        records = self._read_records()
        records.sort(key=lambda item: item.created_at, reverse=True)
        return RagLogListResponse(
            logs=records[offset : offset + resolved_limit],
            limit=resolved_limit,
            offset=offset,
            total=len(records),
        )

    def get_log(self, log_id: str) -> RagLogRecord:
        for record in self._read_records():
            if record.log_id == log_id:
                return record
        raise AppError("RAG log not found.", 404, "RAG_LOG_NOT_FOUND")

    def _build_record(
        self,
        response: RagChatResponse,
        retrieval: EnhancedRetrievalSearchResponse,
    ) -> RagLogRecord:
        risk_count = 0
        missing_count = 0
        for source in response.sources:
            value = source.metadata.get("possible_prompt_injection")
            if value is True:
                risk_count += 1
            elif not isinstance(value, bool):
                missing_count += 1

        return RagLogRecord(
            log_id=str(uuid4()),
            created_at=datetime.now(timezone.utc).isoformat(),
            content_logged=self.settings.rag_log_content_enabled,
            original_question=(
                response.original_question
                if self.settings.rag_log_content_enabled
                else None
            ),
            standalone_query=(
                response.standalone_query
                if self.settings.rag_log_content_enabled
                else None
            ),
            query_was_rewritten=response.query_was_rewritten,
            retrieval_top_n=response.retrieval_top_n,
            rerank_top_k=response.rerank_top_k,
            use_rerank=response.use_rerank,
            used_reranker=response.used_reranker,
            use_query_condense=response.use_query_condense,
            candidate_chunk_ids=[item.chunk_id for item in retrieval.candidates],
            retrieval_distances=[
                item.retrieval_distance for item in retrieval.candidates
            ],
            reranked_chunk_ids=[
                item.chunk_id for item in retrieval.reranked_results
            ],
            rerank_scores=[
                item.rerank_score for item in retrieval.reranked_results
            ],
            final_source_ids=[source.source_id for source in response.sources],
            final_chunk_ids=[source.chunk_id for source in response.sources],
            final_source_previews=(
                [
                    source.text_preview[
                        : self.settings.rag_logs_max_source_preview_chars
                    ]
                    for source in response.sources
                ]
                if self.settings.rag_log_content_enabled
                else []
            ),
            answer=(
                response.answer[: self.settings.rag_logs_max_answer_chars]
                if self.settings.rag_log_content_enabled
                else None
            ),
            model=response.model,
            usage=self._safe_usage(response.usage),
            latency_ms=response.latency_ms,
            warnings=list(response.warnings),
            conversation_id=response.conversation_id,
            saved=response.saved,
            possible_prompt_injection_source_count=risk_count,
            prompt_injection_scan_missing_source_count=missing_count,
        )

    def _read_records(self) -> list[RagLogRecord]:
        if not self.path.exists():
            return []
        records: list[RagLogRecord] = []
        try:
            with _JSONL_LOCK, self.path.open("r", encoding="utf-8") as file:
                for line in file:
                    try:
                        records.append(RagLogRecord.model_validate_json(line))
                    except (ValidationError, ValueError):
                        logger.warning("Skipped invalid RAG JSONL record.")
        except OSError as exc:
            raise AppError(
                "Failed to read RAG logs.",
                500,
                "RAG_LOG_READ_FAILED",
            ) from exc
        return records

    def _safe_usage(self, value: Any) -> dict[str, Any] | None:
        if not isinstance(value, dict):
            return None
        safe = {
            key: value[key]
            for key in _ALLOWED_USAGE_KEYS
            if key in value and isinstance(value[key], int | float)
        }
        return safe or None

    def _validate_settings(self) -> None:
        if not (
            1 <= self.settings.rag_logs_max_answer_chars <= 20000
            and 1 <= self.settings.rag_logs_max_source_preview_chars <= 2000
            and 1
            <= self.settings.rag_logs_list_default_limit
            <= self.settings.rag_logs_list_max_limit
            <= 200
        ):
            raise AppError(
                "RAG logs settings are out of range.",
                500,
                "RAG_LOGS_CONFIG_OUT_OF_RANGE",
            )
