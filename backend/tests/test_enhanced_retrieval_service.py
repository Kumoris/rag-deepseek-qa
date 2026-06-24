from __future__ import annotations

from app.core.config import Settings
from app.schemas.retrieval import (
    EnhancedRetrievalSearchRequest,
    RetrievalSearchResponse,
    RerankedChunk,
    RetrievedChunk,
)
from app.services.enhanced_retrieval_service import EnhancedRetrievalService
from app.services.reranker_service import RerankServiceResult
from app.services.embedding_service import EXPECTED_BGE_M3_DENSE_DIMENSION


def settings(**kwargs) -> Settings:
    defaults = {
        "upload_dir": "C:/tmp/uploads",
        "parsed_dir": "C:/tmp/parsed",
        "chunks_dir": "C:/tmp/chunks",
        "chroma_persist_dir": "C:/tmp/chroma",
        "documents_metadata_path": "C:/tmp/documents/metadata.json",
    }
    defaults.update(kwargs)
    return Settings(**defaults)


def candidate(chunk_id: str, rank: int) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        text=f"text {rank}",
        retrieval_distance=0.1 * rank,
        retrieval_rank=rank,
        metadata={"chunk_id": chunk_id},
    )


class FakeRetrievalService:
    def __init__(self, candidates=None, warnings=None):
        self.calls = []
        self.candidates = candidates if candidates is not None else [candidate("c1", 1), candidate("c2", 2)]
        self.warnings = warnings or []

    def search(self, query, top_n=None):
        self.calls.append((query, top_n))
        return RetrievalSearchResponse(
            query=query,
            top_n=top_n or 20,
            embedding_model="BAAI/bge-m3",
            embedding_dimension=EXPECTED_BGE_M3_DENSE_DIMENSION,
            collection="rag_chunks",
            candidates=self.candidates,
            warnings=self.warnings,
        )


class FakeRerankerService:
    def __init__(self, result=None):
        self.calls = []
        self.result = result

    def rerank(self, query, candidates, top_k):
        self.calls.append((query, candidates, top_k))
        if self.result is not None:
            return self.result
        return RerankServiceResult(
            [
                RerankedChunk(
                    chunk_id="c2",
                    text="text 2",
                    retrieval_distance=0.2,
                    retrieval_rank=2,
                    rerank_score=9.0,
                    rerank_rank=1,
                    metadata={"chunk_id": "c2"},
                )
            ],
            ["RERANK_WARN"],
            True,
        )


def test_enhanced_retrieval_reranks_and_preserves_dense_candidates():
    retrieval = FakeRetrievalService(warnings=["DENSE_WARN"])
    reranker = FakeRerankerService()
    service = EnhancedRetrievalService(settings=settings(), retrieval_service=retrieval, reranker_service=reranker)

    response = service.search(EnhancedRetrievalSearchRequest(query="q", retrieval_top_n=2, rerank_top_k=1, use_rerank=True))

    assert retrieval.calls == [("q", 2)]
    assert reranker.calls[0][2] == 1
    assert response.used_reranker is True
    assert response.use_rerank is True
    assert [item.chunk_id for item in response.candidates] == ["c1", "c2"]
    assert [item.chunk_id for item in response.reranked_results] == ["c2"]
    assert response.warnings == ["DENSE_WARN", "RERANK_WARN"]


def test_enhanced_retrieval_disabled_does_not_call_reranker():
    retrieval = FakeRetrievalService()
    reranker = FakeRerankerService()
    service = EnhancedRetrievalService(settings=settings(rerank_enabled=True), retrieval_service=retrieval, reranker_service=reranker)

    response = service.search(EnhancedRetrievalSearchRequest(query="q", top_n=2, rerank_top_k=1, use_rerank=False))

    assert reranker.calls == []
    assert response.used_reranker is False
    assert response.use_rerank is False
    assert response.top_n == response.retrieval_top_n == 2
    assert response.reranked_results[0].chunk_id == "c1"
    assert response.reranked_results[0].rerank_score is None


def test_enhanced_retrieval_uses_settings_rerank_default_and_handles_empty_candidates():
    retrieval = FakeRetrievalService(candidates=[], warnings=["NO_RETRIEVAL_RESULTS"])
    reranker = FakeRerankerService()
    service = EnhancedRetrievalService(settings=settings(rerank_enabled=True), retrieval_service=retrieval, reranker_service=reranker)

    response = service.search(EnhancedRetrievalSearchRequest(query="q"))

    assert response.use_rerank is True
    assert response.used_reranker is False
    assert response.reranked_results == []
    assert reranker.calls == []
    assert response.warnings == ["NO_RETRIEVAL_RESULTS"]


def test_enhanced_retrieval_request_use_rerank_overrides_settings():
    retrieval = FakeRetrievalService()
    reranker = FakeRerankerService()
    service = EnhancedRetrievalService(settings=settings(rerank_enabled=False), retrieval_service=retrieval, reranker_service=reranker)

    response = service.search(EnhancedRetrievalSearchRequest(query="q", use_rerank=True))

    assert response.use_rerank is True
    assert response.used_reranker is True
