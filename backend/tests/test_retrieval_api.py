from __future__ import annotations

import json

import pytest

from app.api import routes_retrieval
from app.api.routes_retrieval import (
    get_retrieval_chroma_service,
    get_retrieval_embedding_service,
    get_retrieval_service,
    get_retrieval_settings,
)
from app.core.config import Settings
from app.main import app
from app.schemas.retrieval import NO_RETRIEVAL_RESULTS, RETRIEVAL_TEXT_MISSING, RetrievalSearchResponse
from app.services.embedding_service import EXPECTED_BGE_M3_DENSE_DIMENSION


class FakeEmbeddingService:
    model_name = "BAAI/bge-m3"

    def embed_text(self, query):
        return [0.1] * EXPECTED_BGE_M3_DENSE_DIMENSION


class FakeCollection:
    def __init__(self, result):
        self.result = result
        self.query_kwargs = None

    def query(self, **kwargs):
        self.query_kwargs = kwargs
        return self.result


class FakeChromaService:
    def __init__(self, result):
        self.collection = FakeCollection(result)

    def get_collection(self):
        return self.collection


@pytest.fixture
def temp_retrieval_app(tmp_path):
    settings = Settings(
        upload_dir=str(tmp_path / "uploads"),
        parsed_dir=str(tmp_path / "parsed"),
        chunks_dir=str(tmp_path / "chunks"),
        chroma_persist_dir=str(tmp_path / "chroma"),
        documents_metadata_path=str(tmp_path / "documents" / "metadata.json"),
        retrieval_top_n=3,
        rerank_top_k=3,
        rerank_enabled=False,
    )
    result = {
        "ids": [["doc1_000000"]],
        "documents": [["RAG text"]],
        "metadatas": [[{
            "document_id": "doc1",
            "chunk_id": "doc1_000000",
            "chunk_index": 0,
            "page_number": 1,
            "stored_filename": "C:/unsafe/doc1.txt",
            "upload_path": "C:/secret/doc1.txt",
        }]],
        "distances": [[0.2]],
    }
    chroma = FakeChromaService(result)
    app.dependency_overrides[get_retrieval_settings] = lambda: settings
    app.dependency_overrides[get_retrieval_embedding_service] = lambda: FakeEmbeddingService()
    app.dependency_overrides[get_retrieval_chroma_service] = lambda: chroma
    try:
        yield settings, chroma
    finally:
        app.dependency_overrides.pop(get_retrieval_settings, None)
        app.dependency_overrides.pop(get_retrieval_embedding_service, None)
        app.dependency_overrides.pop(get_retrieval_chroma_service, None)
        app.dependency_overrides.pop(get_retrieval_service, None)


def test_retrieval_api_uses_default_top_n(client, temp_retrieval_app):
    settings, chroma = temp_retrieval_app

    response = client.post("/api/retrieval/search", json={"query": "什么是 RAG？"})

    assert response.status_code == 200
    data = response.json()
    assert data["query"] == "什么是 RAG？"
    assert data["top_n"] == settings.retrieval_top_n
    assert data["embedding_model"] == "BAAI/bge-m3"
    assert data["embedding_dimension"] == EXPECTED_BGE_M3_DENSE_DIMENSION
    assert data["collection"] == "rag_chunks_v2"
    assert data["candidates"][0]["retrieval_distance"] == 0.2
    assert data["candidates"][0]["retrieval_rank"] == 1
    assert data["candidates"][0]["metadata"]["stored_filename"] == "doc1.txt"
    payload = json.dumps(data, ensure_ascii=False)
    assert "embeddings" not in payload
    assert "upload_path" not in payload
    assert str(settings.chroma_persist_path) not in payload
    assert "DEEPSEEK_API_KEY" not in payload
    assert "traceback" not in payload.lower()
    assert "query_texts" not in chroma.collection.query_kwargs


def test_retrieval_api_uses_request_top_n(client, temp_retrieval_app):
    response = client.post("/api/retrieval/search", json={"query": "RAG", "top_n": 2})

    assert response.status_code == 200
    assert response.json()["top_n"] == 2


def test_retrieval_api_declares_utf8_json(client, temp_retrieval_app):
    response = client.post("/api/retrieval/search", json={"query": "中山大学", "top_n": 2})

    assert response.status_code == 200
    assert "charset=utf-8" in response.headers["content-type"]


@pytest.mark.parametrize("top_n", [0, 101])
def test_retrieval_api_rejects_request_top_n_out_of_range(client, temp_retrieval_app, top_n):
    response = client.post("/api/retrieval/search", json={"query": "RAG", "top_n": top_n})

    assert response.status_code == 422


def test_retrieval_api_rejects_blank_query(client, temp_retrieval_app):
    response = client.post("/api/retrieval/search", json={"query": "   "})

    assert response.status_code == 400
    assert response.json()["error_code"] == "RERANK_QUERY_EMPTY"


def test_retrieval_api_empty_results_warning(client, temp_retrieval_app):
    _, chroma = temp_retrieval_app
    chroma.collection.result = {"ids": [[]], "documents": [[]], "metadatas": [[]], "distances": [[]]}

    response = client.post("/api/retrieval/search", json={"query": "RAG"})

    assert response.status_code == 200
    assert response.json()["candidates"] == []
    assert response.json()["warnings"] == [NO_RETRIEVAL_RESULTS]


def test_retrieval_api_all_filtered_warning_without_no_results(client, temp_retrieval_app):
    _, chroma = temp_retrieval_app
    chroma.collection.result = {
        "ids": [["id1"]],
        "documents": [[None]],
        "metadatas": [[{}]],
        "distances": [[0.2]],
    }

    response = client.post("/api/retrieval/search", json={"query": "RAG"})

    assert response.status_code == 200
    assert response.json()["candidates"] == []
    assert response.json()["warnings"] == [RETRIEVAL_TEXT_MISSING]


def test_retrieval_api_uses_threadpool(client, monkeypatch):
    called = {"threadpool": False}

    class FakeService:
        def search(self, query, top_n=None):
            return RetrievalSearchResponse(
                query=query,
                top_n=top_n or 1,
                embedding_model="BAAI/bge-m3",
                embedding_dimension=EXPECTED_BGE_M3_DENSE_DIMENSION,
                collection="rag_chunks",
                candidates=[],
                warnings=[],
            )

    async def fake_run_in_threadpool(func, *args):
        called["threadpool"] = True
        return func(*args)

    app.dependency_overrides[get_retrieval_service] = lambda: FakeService()
    monkeypatch.setattr(routes_retrieval, "run_in_threadpool", fake_run_in_threadpool)
    try:
        response = client.post("/api/retrieval/search", json={"query": "RAG", "top_n": 1})
    finally:
        app.dependency_overrides.pop(get_retrieval_service, None)

    assert response.status_code == 200
    assert called["threadpool"] is True


