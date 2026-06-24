from __future__ import annotations

from app.api import routes_retrieval
from app.api.routes_retrieval import get_enhanced_retrieval_service
from app.main import app
from app.schemas.retrieval import EnhancedRetrievalSearchResponse, RerankedChunk, RetrievedChunk
from app.services.embedding_service import EXPECTED_BGE_M3_DENSE_DIMENSION


class FakeEnhancedRetrievalService:
    def __init__(self):
        self.requests = []

    def search(self, request):
        self.requests.append(request)
        retrieval_top_n = request.retrieval_top_n if request.retrieval_top_n is not None else request.top_n or 20
        rerank_top_k = request.rerank_top_k or 5
        use_rerank = request.use_rerank if request.use_rerank is not None else True
        candidate = RetrievedChunk(
            chunk_id="c1",
            text="RAG text",
            retrieval_distance=0.1,
            retrieval_rank=1,
            metadata={"chunk_id": "c1"},
        )
        return EnhancedRetrievalSearchResponse(
            query=request.query,
            top_n=retrieval_top_n,
            retrieval_top_n=retrieval_top_n,
            rerank_top_k=rerank_top_k,
            use_rerank=use_rerank,
            used_reranker=use_rerank,
            embedding_model="BAAI/bge-m3",
            embedding_dimension=EXPECTED_BGE_M3_DENSE_DIMENSION,
            reranker_model="BAAI/bge-reranker-v2-m3",
            collection="rag_chunks",
            candidates=[candidate],
            reranked_results=[
                RerankedChunk(
                    chunk_id="c1",
                    text="RAG text",
                    retrieval_distance=0.1,
                    retrieval_rank=1,
                    rerank_score=1.5 if use_rerank else None,
                    rerank_rank=1,
                    metadata={"chunk_id": "c1"},
                )
            ],
            warnings=[],
        )


def test_retrieval_search_supports_old_top_n_field(client):
    service = FakeEnhancedRetrievalService()
    app.dependency_overrides[get_enhanced_retrieval_service] = lambda: service
    try:
        response = client.post("/api/retrieval/search", json={"query": "RAG", "top_n": 7})
    finally:
        app.dependency_overrides.pop(get_enhanced_retrieval_service, None)

    assert response.status_code == 200
    data = response.json()
    assert data["top_n"] == data["retrieval_top_n"] == 7
    assert "reranked_results" in data
    assert "embeddings" not in str(data)


def test_retrieval_search_supports_rerank_fields(client):
    service = FakeEnhancedRetrievalService()
    app.dependency_overrides[get_enhanced_retrieval_service] = lambda: service
    try:
        response = client.post(
            "/api/retrieval/search",
            json={"query": "RAG", "retrieval_top_n": 20, "rerank_top_k": 5, "use_rerank": False},
        )
    finally:
        app.dependency_overrides.pop(get_enhanced_retrieval_service, None)

    assert response.status_code == 200
    data = response.json()
    assert data["use_rerank"] is False
    assert data["used_reranker"] is False
    assert data["reranked_results"][0]["rerank_score"] is None


def test_retrieval_search_rejects_mismatched_top_n_aliases(client):
    response = client.post(
        "/api/retrieval/search",
        json={"query": "RAG", "top_n": 5, "retrieval_top_n": 6},
    )

    assert response.status_code == 422


def test_retrieval_search_uses_threadpool(client, monkeypatch):
    called = {"threadpool": False}
    service = FakeEnhancedRetrievalService()

    async def fake_run_in_threadpool(func, *args):
        called["threadpool"] = True
        return func(*args)

    app.dependency_overrides[get_enhanced_retrieval_service] = lambda: service
    monkeypatch.setattr(routes_retrieval, "run_in_threadpool", fake_run_in_threadpool)
    try:
        response = client.post("/api/retrieval/search", json={"query": "RAG"})
    finally:
        app.dependency_overrides.pop(get_enhanced_retrieval_service, None)

    assert response.status_code == 200
    assert called["threadpool"] is True
