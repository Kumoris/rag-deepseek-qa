from __future__ import annotations

from app.core.config import Settings
from app.schemas.retrieval import (
    EnhancedRetrievalSearchRequest,
    RetrievalSearchResponse,
    RerankedChunk,
    RetrievedChunk,
)
from app.services.enhanced_retrieval_service import (
    RAG_NO_SOURCE_PASSED_QUALITY_GATE,
    RAG_SOURCE_POSSIBLE_PROMPT_INJECTION_EXCLUDED,
    RAG_SOURCE_PROMPT_INJECTION_SCAN_MISSING_EXCLUDED,
    RERANK_SCORE_THRESHOLD_FILTERED,
    RETRIEVAL_DISTANCE_THRESHOLD_FILTERED,
    EnhancedRetrievalService,
)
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
        metadata={"chunk_id": chunk_id, "possible_prompt_injection": False},
    )


def candidate_with_scan(chunk_id: str, rank: int, scan_value) -> RetrievedChunk:
    value = candidate(chunk_id, rank)
    if scan_value == "missing":
        value.metadata.pop("possible_prompt_injection")
    else:
        value.metadata["possible_prompt_injection"] = scan_value
    return value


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
                    metadata={"chunk_id": "c2", "possible_prompt_injection": False},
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


def test_unsafe_and_unscanned_sources_remain_diagnostics_but_never_reach_reranker():
    candidates = [
        candidate_with_scan("safe", 1, False),
        candidate_with_scan("unsafe", 2, True),
        candidate_with_scan("legacy", 3, "missing"),
    ]
    retrieval = FakeRetrievalService(candidates=candidates)
    reranker = FakeRerankerService()
    service = EnhancedRetrievalService(
        settings=settings(), retrieval_service=retrieval, reranker_service=reranker
    )

    response = service.search(EnhancedRetrievalSearchRequest(query="q"))

    assert [item.chunk_id for item in response.candidates] == ["safe", "unsafe", "legacy"]
    assert [item.chunk_id for item in reranker.calls[0][1]] == ["safe"]
    assert RAG_SOURCE_POSSIBLE_PROMPT_INJECTION_EXCLUDED in response.warnings
    assert RAG_SOURCE_PROMPT_INJECTION_SCAN_MISSING_EXCLUDED in response.warnings


def test_all_unsafe_sources_are_excluded_without_calling_reranker():
    retrieval = FakeRetrievalService(
        candidates=[
            candidate_with_scan("unsafe", 1, True),
            candidate_with_scan("legacy", 2, "missing"),
        ]
    )
    reranker = FakeRerankerService()
    service = EnhancedRetrievalService(
        settings=settings(), retrieval_service=retrieval, reranker_service=reranker
    )

    response = service.search(EnhancedRetrievalSearchRequest(query="q"))

    assert response.reranked_results == []
    assert reranker.calls == []
    assert RAG_NO_SOURCE_PASSED_QUALITY_GATE not in response.warnings


def test_dense_distance_gate_includes_boundary_and_reports_all_filtered():
    retrieval = FakeRetrievalService(
        candidates=[candidate("boundary", 2), candidate("outside", 3)]
    )
    reranker = FakeRerankerService()
    service = EnhancedRetrievalService(
        settings=settings(retrieval_max_distance=0.2),
        retrieval_service=retrieval,
        reranker_service=reranker,
    )

    response = service.search(
        EnhancedRetrievalSearchRequest(query="q", use_rerank=False)
    )

    assert [item.chunk_id for item in response.reranked_results] == ["boundary"]
    assert RETRIEVAL_DISTANCE_THRESHOLD_FILTERED in response.warnings
    assert RAG_NO_SOURCE_PASSED_QUALITY_GATE not in response.warnings

    all_filtered = EnhancedRetrievalService(
        settings=settings(retrieval_max_distance=0.05),
        retrieval_service=FakeRetrievalService(candidates=[candidate("outside", 1)]),
        reranker_service=FakeRerankerService(),
    ).search(EnhancedRetrievalSearchRequest(query="q", use_rerank=False))
    assert all_filtered.reranked_results == []
    assert RAG_NO_SOURCE_PASSED_QUALITY_GATE in all_filtered.warnings


def test_rerank_score_gate_includes_boundary_and_is_ignored_on_fallback():
    reranked = [
        RerankedChunk(
            chunk_id="boundary",
            text="text",
            retrieval_distance=0.1,
            retrieval_rank=1,
            rerank_score=0.5,
            rerank_rank=1,
            metadata={"possible_prompt_injection": False},
        ),
        RerankedChunk(
            chunk_id="below",
            text="text",
            retrieval_distance=0.2,
            retrieval_rank=2,
            rerank_score=0.49,
            rerank_rank=2,
            metadata={"possible_prompt_injection": False},
        ),
    ]
    service = EnhancedRetrievalService(
        settings=settings(rerank_min_score=0.5),
        retrieval_service=FakeRetrievalService(),
        reranker_service=FakeRerankerService(RerankServiceResult(reranked, [], True)),
    )

    response = service.search(EnhancedRetrievalSearchRequest(query="q"))

    assert [item.chunk_id for item in response.reranked_results] == ["boundary"]
    assert RERANK_SCORE_THRESHOLD_FILTERED in response.warnings

    fallback = EnhancedRetrievalService(
        settings=settings(rerank_min_score=999),
        retrieval_service=FakeRetrievalService(),
        reranker_service=FakeRerankerService(
            RerankServiceResult(
                [
                    RerankedChunk(
                        chunk_id="c1",
                        text="text 1",
                        retrieval_distance=0.1,
                        retrieval_rank=1,
                        rerank_score=None,
                        rerank_rank=1,
                        metadata={"possible_prompt_injection": False},
                    )
                ],
                ["RERANK_FALLBACK_DENSE"],
                False,
            )
        ),
    ).search(EnhancedRetrievalSearchRequest(query="q"))
    assert [item.chunk_id for item in fallback.reranked_results] == ["c1"]
    assert RERANK_SCORE_THRESHOLD_FILTERED not in fallback.warnings
