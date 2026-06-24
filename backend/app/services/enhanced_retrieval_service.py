from __future__ import annotations

from app.core.config import Settings
from app.core.exceptions import AppError
from app.schemas.retrieval import (
    EnhancedRetrievalSearchRequest,
    EnhancedRetrievalSearchResponse,
)
from app.services.reranker_service import build_dense_fallback_results, dedupe_warnings, RerankerService
from app.services.retrieval_service import RetrievalService


class EnhancedRetrievalService:
    def __init__(
        self,
        *,
        settings: Settings,
        retrieval_service: RetrievalService,
        reranker_service: RerankerService,
    ):
        self.settings = settings
        self.retrieval_service = retrieval_service
        self.reranker_service = reranker_service

    def search(self, request: EnhancedRetrievalSearchRequest) -> EnhancedRetrievalSearchResponse:
        if not isinstance(request.query, str) or not request.query.strip():
            raise AppError("Rerank query cannot be empty.", 400, "RERANK_QUERY_EMPTY")

        retrieval_top_n = self._resolve_retrieval_top_n(request)
        rerank_top_k = self._resolve_rerank_top_k(request)
        use_rerank = request.use_rerank if request.use_rerank is not None else self.settings.rerank_enabled

        dense_result = self.retrieval_service.search(request.query, top_n=retrieval_top_n)
        warnings = list(dense_result.warnings)
        used_reranker = False
        reranked_results = []

        if not dense_result.candidates:
            reranked_results = []
        elif not use_rerank:
            reranked_results = build_dense_fallback_results(dense_result.candidates, rerank_top_k)
        else:
            rerank_result = self.reranker_service.rerank(request.query, dense_result.candidates, rerank_top_k)
            reranked_results = rerank_result.reranked_results
            used_reranker = rerank_result.used_reranker
            warnings.extend(rerank_result.warnings)

        return EnhancedRetrievalSearchResponse(
            query=request.query,
            top_n=retrieval_top_n,
            retrieval_top_n=retrieval_top_n,
            rerank_top_k=rerank_top_k,
            use_rerank=use_rerank,
            used_reranker=used_reranker,
            embedding_model=dense_result.embedding_model,
            embedding_dimension=dense_result.embedding_dimension,
            reranker_model=self.settings.reranker_model,
            collection=dense_result.collection,
            candidates=dense_result.candidates,
            reranked_results=reranked_results,
            warnings=dedupe_warnings(warnings),
        )

    def _resolve_retrieval_top_n(self, request: EnhancedRetrievalSearchRequest) -> int:
        resolved = request.retrieval_top_n if request.retrieval_top_n is not None else request.top_n
        resolved = resolved if resolved is not None else self.settings.retrieval_top_n
        if not (1 <= resolved <= 100):
            raise AppError("retrieval_top_n must be between 1 and 100.", 400, "RETRIEVAL_TOP_N_OUT_OF_RANGE")
        return resolved

    def _resolve_rerank_top_k(self, request: EnhancedRetrievalSearchRequest) -> int:
        resolved = request.rerank_top_k if request.rerank_top_k is not None else self.settings.rerank_top_k
        if not (1 <= resolved <= 100):
            raise AppError("rerank_top_k must be between 1 and 100.", 400, "RERANK_TOP_K_OUT_OF_RANGE")
        return resolved
