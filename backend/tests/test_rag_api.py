from __future__ import annotations

import pytest

from app.api import routes_rag
from app.api.routes_rag import get_rag_answer_service
from app.core.exceptions import AppError
from app.main import app
from app.schemas.rag import RagChatResponse


class FakeRagAnswerService:
    def __init__(self, exc=None):
        self.calls = []
        self.exc = exc

    def answer(self, request):
        self.calls.append(request)
        if self.exc:
            raise self.exc
        return RagChatResponse(
            answer="根据资料，RAG 是检索增强生成。[1]",
            original_question=request.question,
            standalone_query=request.question,
            query_was_rewritten=False,
            use_query_condense=request.use_query_condense if request.use_query_condense is not None else True,
            retrieval_top_n=request.retrieval_top_n or 20,
            rerank_top_k=request.rerank_top_k or 5,
            use_rerank=request.use_rerank if request.use_rerank is not None else True,
            used_reranker=True,
            sources=[],
            model="deepseek-v4-flash",
            usage={"total_tokens": 10},
            latency_ms=1,
            warnings=[],
        )


def test_rag_api_returns_response(client):
    service = FakeRagAnswerService()
    app.dependency_overrides[get_rag_answer_service] = lambda: service
    try:
        response = client.post("/api/chat/rag", json={"question": "RAG 是什么？", "use_query_condense": False})
    finally:
        app.dependency_overrides.pop(get_rag_answer_service, None)

    assert response.status_code == 200
    data = response.json()
    for key in [
        "answer",
        "original_question",
        "standalone_query",
        "query_was_rewritten",
        "use_query_condense",
        "retrieval_top_n",
        "rerank_top_k",
        "use_rerank",
        "used_reranker",
        "sources",
        "model",
        "usage",
        "latency_ms",
        "warnings",
    ]:
        assert key in data
    assert "used_query_condense" not in data
    assert "embeddings" not in str(data)
    assert "api_key" not in str(data).lower()
    assert "traceback" not in str(data).lower()
    assert service.calls[0].question == "RAG 是什么？"


@pytest.mark.parametrize("payload", [
    {"question": "q", "retrieval_top_n": 0},
    {"question": "q", "rerank_top_k": 101},
])
def test_rag_api_request_bounds_return_422(client, payload):
    response = client.post("/api/chat/rag", json=payload)

    assert response.status_code == 422


def test_rag_api_service_app_error_is_safe(client):
    service = FakeRagAnswerService(AppError("Conversation ID is invalid.", 400, "CONVERSATION_ID_INVALID"))
    app.dependency_overrides[get_rag_answer_service] = lambda: service
    try:
        response = client.post("/api/chat/rag", json={"question": "q", "conversation_id": "abc"})
    finally:
        app.dependency_overrides.pop(get_rag_answer_service, None)

    assert response.status_code == 400
    assert response.json()["error_code"] == "CONVERSATION_ID_INVALID"
    assert "traceback" not in str(response.json()).lower()


def test_rag_api_uses_threadpool(client, monkeypatch):
    called = {"threadpool": False}
    service = FakeRagAnswerService()

    async def fake_run_in_threadpool(func, *args):
        called["threadpool"] = True
        return func(*args)

    app.dependency_overrides[get_rag_answer_service] = lambda: service
    monkeypatch.setattr(routes_rag, "run_in_threadpool", fake_run_in_threadpool)
    try:
        response = client.post("/api/chat/rag", json={"question": "q"})
    finally:
        app.dependency_overrides.pop(get_rag_answer_service, None)

    assert response.status_code == 200
    assert called["threadpool"] is True

