from __future__ import annotations

import math
import threading
from dataclasses import dataclass
from typing import Any

from app.core.config import Settings, get_settings
from app.core.exceptions import AppError
from app.schemas.retrieval import (
    RERANK_CANDIDATE_TEXT_INVALID,
    RERANKER_LOAD_FAILED_FALLBACK,
    RERANKER_PREDICT_FAILED_FALLBACK,
    RERANKER_SCORE_COUNT_MISMATCH_FALLBACK,
    RERANKER_SCORE_INVALID_FALLBACK,
    RETRIEVAL_TOP_N_MAX,
    RETRIEVAL_TOP_N_MIN,
    RerankedChunk,
    RetrievedChunk,
)


DEFAULT_RERANK_TOP_K = 5
MAX_RERANK_TOP_K = RETRIEVAL_TOP_N_MAX


class RerankerLoadError(Exception):
    pass


class RerankerPredictError(Exception):
    pass


class RerankerScoreInvalidError(Exception):
    pass


@dataclass
class RerankServiceResult:
    reranked_results: list[RerankedChunk]
    warnings: list[str]
    used_reranker: bool


def _cross_encoder_class() -> type[Any]:
    from sentence_transformers import CrossEncoder

    return CrossEncoder


def dedupe_warnings(warnings: list[str]) -> list[str]:
    return list(dict.fromkeys(warnings))


def build_dense_fallback_results(
    candidates: list[RetrievedChunk],
    top_k: int,
) -> list[RerankedChunk]:
    return [
        _to_reranked_chunk(candidate, rerank_rank=index, rerank_score=None)
        for index, candidate in enumerate(candidates[:top_k], start=1)
    ]


def _to_reranked_chunk(
    candidate: RetrievedChunk,
    *,
    rerank_rank: int,
    rerank_score: float | None,
) -> RerankedChunk:
    return RerankedChunk(
        chunk_id=candidate.chunk_id,
        document_id=candidate.document_id,
        chunk_index=candidate.chunk_index,
        page_number=candidate.page_number,
        text=candidate.text if isinstance(candidate.text, str) else "",
        retrieval_distance=candidate.retrieval_distance,
        retrieval_rank=candidate.retrieval_rank,
        rerank_score=rerank_score,
        rerank_rank=rerank_rank,
        metadata=dict(candidate.metadata),
    )


class RerankerService:
    def __init__(self, model_name: str):
        self.model_name = model_name
        self._model: Any | None = None
        self._load_lock = threading.Lock()

    def get_model(self) -> Any:
        if self._model is None:
            with self._load_lock:
                if self._model is None:
                    try:
                        self._model = _cross_encoder_class()(self.model_name)
                    except Exception as exc:
                        raise RerankerLoadError from exc
        return self._model

    def score_pairs(self, query: str, passages: list[str]) -> list[float]:
        pairs = [(query, passage) for passage in passages]
        try:
            raw_scores = self.get_model().predict(
                pairs,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
        except RerankerLoadError:
            raise
        except Exception as exc:
            raise RerankerPredictError from exc
        return self._to_python_scores(raw_scores)

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        top_k: int,
    ) -> RerankServiceResult:
        self._validate_query_and_top_k(query, top_k)
        rerankable, warnings = self._rerankable_candidates(candidates)
        if not rerankable:
            return RerankServiceResult(
                build_dense_fallback_results(candidates, top_k),
                dedupe_warnings(warnings),
                False,
            )

        try:
            scores = self.score_pairs(query, [candidate.text for candidate in rerankable])
        except RerankerLoadError:
            return self._fallback(candidates, top_k, warnings + [RERANKER_LOAD_FAILED_FALLBACK])
        except RerankerPredictError:
            return self._fallback(candidates, top_k, warnings + [RERANKER_PREDICT_FAILED_FALLBACK])
        except RerankerScoreInvalidError:
            return self._fallback(candidates, top_k, warnings + [RERANKER_SCORE_INVALID_FALLBACK])

        if len(scores) != len(rerankable):
            return self._fallback(candidates, top_k, warnings + [RERANKER_SCORE_COUNT_MISMATCH_FALLBACK])

        ranked = sorted(
            zip(rerankable, scores),
            key=lambda item: (-item[1], item[0].retrieval_rank),
        )[:top_k]
        return RerankServiceResult(
            [
                _to_reranked_chunk(candidate, rerank_rank=index, rerank_score=score)
                for index, (candidate, score) in enumerate(ranked, start=1)
            ],
            dedupe_warnings(warnings),
            True,
        )

    def _validate_query_and_top_k(self, query: str, top_k: int) -> None:
        if not isinstance(query, str) or not query.strip():
            raise AppError("Rerank query cannot be empty.", 400, "RERANK_QUERY_EMPTY")
        if not (RETRIEVAL_TOP_N_MIN <= top_k <= MAX_RERANK_TOP_K):
            raise AppError("rerank_top_k must be between 1 and 100.", 400, "RERANK_TOP_K_OUT_OF_RANGE")

    def _rerankable_candidates(self, candidates: list[RetrievedChunk]) -> tuple[list[RetrievedChunk], list[str]]:
        warnings: list[str] = []
        rerankable: list[RetrievedChunk] = []
        for candidate in candidates:
            text = getattr(candidate, "text", None)
            if not isinstance(text, str) or not text.strip():
                warnings.append(RERANK_CANDIDATE_TEXT_INVALID)
                continue
            rerankable.append(candidate)
        return rerankable, warnings

    def _to_python_scores(self, raw_scores: Any) -> list[float]:
        values = raw_scores.tolist() if hasattr(raw_scores, "tolist") else raw_scores
        scores: list[float] = []
        try:
            iterator = list(values)
        except TypeError as exc:
            raise RerankerScoreInvalidError from exc
        for value in iterator:
            if value is None:
                raise RerankerScoreInvalidError
            try:
                score = float(value)
            except (TypeError, ValueError) as exc:
                raise RerankerScoreInvalidError from exc
            if math.isnan(score):
                raise RerankerScoreInvalidError
            scores.append(score)
        return scores

    def _fallback(
        self,
        candidates: list[RetrievedChunk],
        top_k: int,
        warnings: list[str],
    ) -> RerankServiceResult:
        return RerankServiceResult(
            build_dense_fallback_results(candidates, top_k),
            dedupe_warnings(warnings),
            False,
        )

_reranker_service: RerankerService | None = None
_reranker_service_lock = threading.Lock()


def get_reranker_service(settings: Settings | None = None) -> RerankerService:
    global _reranker_service

    resolved_settings = settings or get_settings()
    if _reranker_service is None or _reranker_service.model_name != resolved_settings.reranker_model:
        with _reranker_service_lock:
            if _reranker_service is None or _reranker_service.model_name != resolved_settings.reranker_model:
                _reranker_service = RerankerService(resolved_settings.reranker_model)
    return _reranker_service

