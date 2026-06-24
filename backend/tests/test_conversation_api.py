from __future__ import annotations

from app.api import routes_conversations
from app.api.routes_conversations import get_conversation_service
from app.core.config import Settings
from app.main import app
from app.services.conversation_repository import ConversationRepository
from app.services.conversation_service import ConversationService


def build_service(tmp_path):
    settings = Settings(conversation_db_path=str(tmp_path / "api.sqlite3"))
    repository = ConversationRepository(settings.conversation_db_file)
    repository.init_db()
    return ConversationService(settings, repository)


def test_conversation_api_lifecycle(client, tmp_path):
    service = build_service(tmp_path)
    app.dependency_overrides[get_conversation_service] = lambda: service
    try:
        created_response = client.post("/api/conversations", json={"title": "RAG 学习"})
        assert created_response.status_code == 201
        created = created_response.json()
        conversation_id = created["conversation_id"]
        assert created["message_count"] == 0

        listed = client.get("/api/conversations").json()
        assert listed["total"] == 1
        assert listed["conversations"][0]["conversation_id"] == conversation_id

        detail = client.get(f"/api/conversations/{conversation_id}")
        assert detail.status_code == 200

        messages = client.get(f"/api/conversations/{conversation_id}/messages").json()
        assert messages["messages"] == []
        assert messages["total"] == 0

        deleted = client.delete(f"/api/conversations/{conversation_id}")
        assert deleted.json() == {"conversation_id": conversation_id, "deleted": True}
        assert client.get(f"/api/conversations/{conversation_id}").status_code == 404
    finally:
        app.dependency_overrides.pop(get_conversation_service, None)


def test_conversation_api_validation_and_safe_errors(client, tmp_path):
    service = build_service(tmp_path)
    app.dependency_overrides[get_conversation_service] = lambda: service
    try:
        invalid = client.get("/api/conversations/not-a-uuid")
        assert invalid.status_code == 400
        assert invalid.json()["error_code"] == "CONVERSATION_ID_INVALID"
        assert client.get("/api/conversations?limit=101").status_code == 422
        assert client.get(
            "/api/conversations/550e8400-e29b-41d4-a716-446655440000/messages?limit=201"
        ).status_code == 422
        text = invalid.text.lower()
        assert "traceback" not in text
        assert str(tmp_path).lower() not in text
        assert "api_key" not in text
    finally:
        app.dependency_overrides.pop(get_conversation_service, None)


def test_conversation_routes_use_threadpool(client, tmp_path, monkeypatch):
    service = build_service(tmp_path)
    called = {"value": False}

    async def fake_run_in_threadpool(func, *args):
        called["value"] = True
        return func(*args)

    app.dependency_overrides[get_conversation_service] = lambda: service
    monkeypatch.setattr(routes_conversations, "run_in_threadpool", fake_run_in_threadpool)
    try:
        response = client.post("/api/conversations", json={})
    finally:
        app.dependency_overrides.pop(get_conversation_service, None)

    assert response.status_code == 201
    assert called["value"] is True
