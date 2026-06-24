from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, model_validator


RETRIEVAL_TOP_N_MIN = 1
RETRIEVAL_TOP_N_MAX = 100

NO_RETRIEVAL_RESULTS = "NO_RETRIEVAL_RESULTS"
RETRIEVAL_METADATA_CHUNK_ID_MISMATCH = "RETRIEVAL_METADATA_CHUNK_ID_MISMATCH"
RETRIEVAL_METADATA_MISSING_DOCUMENT_ID = "RETRIEVAL_METADATA_MISSING_DOCUMENT_ID"
RETRIEVAL_METADATA_MISSING_CHUNK_INDEX = "RETRIEVAL_METADATA_MISSING_CHUNK_INDEX"
RETRIEVAL_METADATA_MISSING_PAGE_NUMBER = "RETRIEVAL_METADATA_MISSING_PAGE_NUMBER"
RETRIEVAL_METADATA_INVALID_TYPE = "RETRIEVAL_METADATA_INVALID_TYPE"
RETRIEVAL_DISTANCE_MISSING = "RETRIEVAL_DISTANCE_MISSING"
RETRIEVAL_TEXT_MISSING = "RETRIEVAL_TEXT_MISSING"

RERANKER_LOAD_FAILED_FALLBACK = "RERANKER_LOAD_FAILED_FALLBACK"
RERANKER_PREDICT_FAILED_FALLBACK = "RERANKER_PREDICT_FAILED_FALLBACK"
RERANKER_SCORE_COUNT_MISMATCH_FALLBACK = "RERANKER_SCORE_COUNT_MISMATCH_FALLBACK"
RERANKER_SCORE_INVALID_FALLBACK = "RERANKER_SCORE_INVALID_FALLBACK"
RERANK_CANDIDATE_TEXT_INVALID = "RERANK_CANDIDATE_TEXT_INVALID"

class RetrievalSearchRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_n: int | None = Field(default=None, ge=RETRIEVAL_TOP_N_MIN, le=RETRIEVAL_TOP_N_MAX)


class RetrievedChunk(BaseModel):
    chunk_id: str
    document_id: str | None = None
    chunk_index: int | None = None
    page_number: int | None = None
    text: str
    retrieval_distance: float
    retrieval_rank: int
    metadata: dict[str, Any] = Field(default_factory=dict)


class RetrievalSearchResponse(BaseModel):
    query: str
    top_n: int
    embedding_model: str
    embedding_dimension: int
    collection: str
    candidates: list[RetrievedChunk]
    warnings: list[str] = Field(default_factory=list)

class EnhancedRetrievalSearchRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_n: int | None = Field(default=None, ge=RETRIEVAL_TOP_N_MIN, le=RETRIEVAL_TOP_N_MAX)
    retrieval_top_n: int | None = Field(default=None, ge=RETRIEVAL_TOP_N_MIN, le=RETRIEVAL_TOP_N_MAX)
    rerank_top_k: int | None = Field(default=None, ge=RETRIEVAL_TOP_N_MIN, le=RETRIEVAL_TOP_N_MAX)
    use_rerank: bool | None = None

    @model_validator(mode="after")
    def validate_top_n_aliases(self):
        if (
            self.top_n is not None
            and self.retrieval_top_n is not None
            and self.top_n != self.retrieval_top_n
        ):
            raise ValueError("top_n and retrieval_top_n must match when both are provided")
        return self


class RerankedChunk(BaseModel):
    chunk_id: str
    document_id: str | None = None
    chunk_index: int | None = None
    page_number: int | None = None
    text: str
    retrieval_distance: float
    retrieval_rank: int
    rerank_score: float | None = None
    rerank_rank: int
    metadata: dict[str, Any] = Field(default_factory=dict)


class EnhancedRetrievalSearchResponse(BaseModel):
    query: str
    top_n: int
    retrieval_top_n: int
    rerank_top_k: int
    use_rerank: bool
    used_reranker: bool
    embedding_model: str
    embedding_dimension: int
    reranker_model: str
    collection: str
    candidates: list[RetrievedChunk]
    reranked_results: list[RerankedChunk]
    warnings: list[str] = Field(default_factory=list)

