import pytest
from fastapi.testclient import TestClient

from app.main import app, settings as app_settings


@pytest.fixture
def client(tmp_path):
    original_path = app_settings.conversation_db_path
    original_logs_path = app_settings.rag_logs_path
    app_settings.conversation_db_path = str(tmp_path / "conversations.sqlite3")
    app_settings.rag_logs_path = str(tmp_path / "logs" / "rag_logs.jsonl")
    try:
        with TestClient(app) as test_client:
            yield test_client
    finally:
        app_settings.conversation_db_path = original_path
        app_settings.rag_logs_path = original_logs_path
