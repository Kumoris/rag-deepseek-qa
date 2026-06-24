from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from app.schemas.query_condense import ChatHistoryMessage


class RagChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=8000)
    conversation_id: str | None = None
    history: list[ChatHistoryMessage] = Field(default_factory=list, max_length=50)
    retrieval_top_n: int | None = Field(default=None, ge=1, le=100)
    rerank_top_k: int | None = Field(default=None, ge=1, le=100)
    use_rerank: bool | None = None
    use_query_condense: bool | None = None


class RagSource(BaseModel):
    source_id: str
    chunk_id: str
    document_id: str | None = None
    original_filename: str | None = None
    page_number: int | None = None
    chunk_index: int | None = None
    retrieval_distance: float
    retrieval_rank: int
    rerank_score: float | None = None
    rerank_rank: int | None = None
    text_preview: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class RagChatResponse(BaseModel):
    answer: str
    original_question: str
    standalone_query: str
    query_was_rewritten: bool
    use_query_condense: bool
    retrieval_top_n: int
    rerank_top_k: int
    use_rerank: bool
    used_reranker: bool
    sources: list[RagSource]
    model: str | None = None
    usage: dict[str, Any] | None = None
    latency_ms: int
    warnings: list[str] = Field(default_factory=list)
    conversation_id: str | None = None
    saved: bool = False
    user_message_id: str | None = None
    assistant_message_id: str | None = None

