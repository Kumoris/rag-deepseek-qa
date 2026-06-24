from __future__ import annotations

import numpy as np

from app.schemas.retrieval import (
    RERANK_CANDIDATE_TEXT_INVALID,
    RERANKER_SCORE_COUNT_MISMATCH_FALLBACK,
    RERANKER_SCORE_INVALID_FALLBACK,
    RetrievedChunk,
)
from app.services import reranker_service as module
from app.services.reranker_service import RerankerService


def chunk(chunk_id: str, text: str, rank: int) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        text=text,
        retrieval_distance=0.1 * rank,
        retrieval_rank=rank,
        metadata={"chunk_id": chunk_id},
    )


class FakeCrossEncoder:
    instances = 0
    pairs = []
    scores = np.array([0.2, 2.5, 2.5], dtype=np.float32)

    def __init__(self, model_name: str):
        FakeCrossEncoder.instances += 1
        self.model_name = model_name

    def predict(self, pairs, convert_to_numpy=True, show_progress_bar=False):
        assert convert_to_numpy is True
        assert show_progress_bar is False
        FakeCrossEncoder.pairs = pairs
        return FakeCrossEncoder.scores


def patch_cross_encoder(monkeypatch, scores=None):
    FakeCrossEncoder.instances = 0
    FakeCrossEncoder.pairs = []
    FakeCrossEncoder.scores = scores if scores is not None else np.array([0.2, 2.5, 2.5], dtype=np.float32)
    monkeypatch.setattr(module, "_cross_encoder_class", lambda: FakeCrossEncoder)


def test_reranker_lazy_loads_once_and_sorts(monkeypatch):
    patch_cross_encoder(monkeypatch)
    service = RerankerService("fake-reranker")
    candidates = [chunk("c1", "passage 1", 1), chunk("c2", "passage 2", 2), chunk("c3", "passage 3", 3)]

    assert service._model is None
    first = service.rerank("query", candidates, top_k=2)
    second = service.rerank("query", candidates, top_k=2)

    assert FakeCrossEncoder.instances == 1
    assert FakeCrossEncoder.pairs == [("query", "passage 1"), ("query", "passage 2"), ("query", "passage 3")]
    assert first.used_reranker is True
    assert [result.chunk_id for result in first.reranked_results] == ["c2", "c3"]
    assert [result.rerank_rank for result in first.reranked_results] == [1, 2]
    assert isinstance(first.reranked_results[0].rerank_score, float)
    assert second.used_reranker is True


def test_reranker_skips_invalid_text_and_keeps_reranking(monkeypatch):
    patch_cross_encoder(monkeypatch, np.array([1.0], dtype=np.float32))
    invalid = RetrievedChunk.model_construct(
        chunk_id="bad",
        text="   ",
        retrieval_distance=0.2,
        retrieval_rank=2,
        metadata={},
    )
    service = RerankerService("fake-reranker")

    result = service.rerank("query", [chunk("ok", "valid", 1), invalid], top_k=2)

    assert result.used_reranker is True
    assert result.warnings == [RERANK_CANDIDATE_TEXT_INVALID]
    assert FakeCrossEncoder.pairs == [("query", "valid")]
    assert [item.chunk_id for item in result.reranked_results] == ["ok"]


def test_reranker_all_invalid_text_falls_back_without_predict(monkeypatch):
    patch_cross_encoder(monkeypatch)
    invalid = RetrievedChunk.model_construct(
        chunk_id="bad",
        text=None,
        retrieval_distance=0.2,
        retrieval_rank=1,
        metadata={},
    )
    service = RerankerService("fake-reranker")

    result = service.rerank("query", [invalid], top_k=1)

    assert result.used_reranker is False
    assert result.warnings == [RERANK_CANDIDATE_TEXT_INVALID]
    assert result.reranked_results[0].rerank_score is None
    assert FakeCrossEncoder.instances == 0


def test_reranker_score_mismatch_and_invalid_score_fallback(monkeypatch):
    service = RerankerService("fake-reranker")
    candidates = [chunk("c1", "one", 1), chunk("c2", "two", 2)]

    patch_cross_encoder(monkeypatch, np.array([1.0], dtype=np.float32))
    mismatch = service.rerank("query", candidates, top_k=2)
    assert mismatch.used_reranker is False
    assert mismatch.warnings == [RERANKER_SCORE_COUNT_MISMATCH_FALLBACK]
    assert [item.rerank_score for item in mismatch.reranked_results] == [None, None]

    patch_cross_encoder(monkeypatch, [1.0, float("nan")])
    invalid = service.rerank("query", candidates, top_k=2)
    assert invalid.used_reranker is False
    assert invalid.warnings == [RERANKER_SCORE_INVALID_FALLBACK]
