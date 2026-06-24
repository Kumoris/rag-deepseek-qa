from __future__ import annotations

import sqlite3

import pytest

from app.core.config import Settings
from app.core.exceptions import AppError
from app.services.conversation_repository import ConversationRepository
from app.services.conversation_service import ConversationService


def make_service(tmp_path, **settings_overrides):
    settings = Settings(
        conversation_db_path=str(tmp_path / "conversation.sqlite3"),
        **settings_overrides,
    )
    repository = ConversationRepository(settings.conversation_db_file)
    repository.init_db()
    return ConversationService(settings, repository), repository


def test_default_title_uuid_and_list_defaults(tmp_path):
    service, _ = make_service(tmp_path)
    created = service.create_conversation("   ")

    assert created.title == "新会话"
    assert service.validate_conversation_id(created.conversation_id) == created.conversation_id
    result = service.list_conversations(None, 0)
    assert result.limit == 20
    assert result.total == 1


def test_invalid_and_missing_conversation_ids(tmp_path):
    service, _ = make_service(tmp_path)
    with pytest.raises(AppError) as invalid:
        service.get_conversation("not-a-uuid")
    assert invalid.value.error_code == "CONVERSATION_ID_INVALID"

    with pytest.raises(AppError) as missing:
        service.get_conversation("550e8400-e29b-41d4-a716-446655440000")
    assert missing.value.error_code == "CONVERSATION_NOT_FOUND"


def test_settings_limits_are_validated(tmp_path):
    settings = Settings(
        conversation_db_path=str(tmp_path / "conversation.sqlite3"),
        conversation_list_default_limit=101,
    )
    with pytest.raises(AppError) as error:
        ConversationService(settings, ConversationRepository(settings.conversation_db_file))
    assert error.value.error_code == "CONVERSATION_LIST_LIMIT_OUT_OF_RANGE"


def test_corrupt_and_dangerous_metadata_is_sanitized(tmp_path):
    service, repository = make_service(tmp_path)
    conversation_id = service.create_conversation(None).conversation_id
    repository.append_rag_turn(
        conversation_id,
        "q",
        "a",
        {"type": "rag_user_question", "api_key": "secret"},
        {
            "type": "rag_assistant_answer",
            "prompt": "hidden",
            "embeddings": [1, 2],
            "sources": [{"chunk_id": "c1", "path": "C:/secret", "text_preview": "safe"}],
        },
    )
    with repository.connect() as conn:
        conn.execute(
            "UPDATE messages SET metadata_json = 'broken' WHERE sequence = 1"
        )

    result = service.list_messages(conversation_id, None, 0)
    assert result.messages[0].metadata == {}
    assistant_metadata = result.messages[1].metadata
    assert assistant_metadata["sources"] == [{"chunk_id": "c1", "text_preview": "safe"}]
    serialized = str(assistant_metadata).lower()
    assert "prompt" not in serialized
    assert "embedding" not in serialized
    assert "secret" not in serialized
