from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class RagLogRecord(BaseModel):
    log_id: str
    created_at: str
    content_logged: bool
    original_question: str | None = None
    standalone_query: str | None = None
    query_was_rewritten: bool
    retrieval_top_n: int
    rerank_top_k: int
    use_rerank: bool
    used_reranker: bool
    use_query_condense: bool
    candidate_chunk_ids: list[str]
    retrieval_distances: list[float | None]
    reranked_chunk_ids: list[str]
    rerank_scores: list[float | None]
    final_source_ids: list[str]
    final_chunk_ids: list[str]
    final_source_previews: list[str]
    answer: str | None = None
    model: str | None
    usage: dict[str, Any] | None
    latency_ms: int
    warnings: list[str] = Field(default_factory=list)
    conversation_id: str | None = None
    saved: bool = False
    possible_prompt_injection_source_count: int = 0
    prompt_injection_scan_missing_source_count: int = 0


class RagLogListResponse(BaseModel):
    logs: list[RagLogRecord]
    limit: int
    offset: int
    total: int
