from __future__ import annotations

import sqlite3

import pytest

from app.core.exceptions import AppError
from app.schemas.rag import RagChatRequest
from app.services.conversation_repository import ConversationRepository
from app.services.conversation_service import ConversationService
from app.services.rag_answer_service import UNABLE_ANSWER
from tests.test_rag_answer_service import (
    FakeChat,
    FakeCondenseService,
    FakeEnhancedRetrievalService,
    enhanced_response,
    make_service,
    settings,
)


def build_conversation_service(tmp_path, **overrides):
    app_settings = settings(
        conversation_db_path=str(tmp_path / "conversation.sqlite3"),
        **overrides,
    )
    repository = ConversationRepository(app_settings.conversation_db_file)
    repository.init_db()
    return app_settings, repository, ConversationService(app_settings, repository)


def test_stateless_mode_does_not_save(tmp_path):
    app_settings, repository, conversations = build_conversation_service(tmp_path)
    conversation_id = conversations.create_conversation("RAG").conversation_id
    rag = make_service(app_settings=app_settings, conversation=conversations)

    response = rag.answer(RagChatRequest(question="RAG 是什么？"))

    assert response.conversation_id is None
    assert response.saved is False
    assert response.user_message_id is None
    assert response.assistant_message_id is None
    assert repository.list_messages(conversation_id, 100, 0)[1] == 0


def test_persistent_mode_uses_history_and_saves_complete_turns(tmp_path):
    app_settings, repository, conversations = build_conversation_service(tmp_path)
    conversation_id = conversations.create_conversation("RAG").conversation_id
    condense = FakeCondenseService()
    chat = FakeChat()
    rag = make_service(
        app_settings=app_settings,
        conversation=conversations,
        condense=condense,
        chat=chat,
    )

    first = rag.answer(RagChatRequest(question="RAG 是什么？", conversation_id=conversation_id))
    second = rag.answer(RagChatRequest(question="它有什么优点？", conversation_id=conversation_id))

    assert first.saved is True
    assert first.user_message_id and first.assistant_message_id
    assert second.conversation_id == conversation_id
    rows, total = repository.list_messages(conversation_id, 100, 0)
    assert total == 4
    assert [row["sequence"] for row in rows] == [1, 2, 3, 4]
    assert repository.get_conversation(conversation_id)["message_count"] == 4
    second_history = condense.calls[1][1]
    assert [(message.role, message.content) for message in second_history] == [
        ("user", "RAG 是什么？"),
        ("assistant", first.answer),
    ]
    assert first.answer not in chat.calls[1][0][1]["content"]


def test_persistent_mode_rejects_ambiguous_or_invalid_history_source(tmp_path):
    app_settings, repository, conversations = build_conversation_service(tmp_path)
    conversation_id = conversations.create_conversation("RAG").conversation_id
    retrieval = FakeEnhancedRetrievalService()
    chat = FakeChat()
    rag = make_service(
        app_settings=app_settings,
        conversation=conversations,
        retrieval=retrieval,
        chat=chat,
    )

    with pytest.raises(AppError) as conflict:
        rag.answer(
            RagChatRequest(
                question="q",
                conversation_id=conversation_id,
                history=[{"role": "user", "content": "history"}],
            )
        )
    assert conflict.value.error_code == "RAG_HISTORY_WITH_CONVERSATION_ID_NOT_SUPPORTED"

    with pytest.raises(AppError) as invalid:
        rag.answer(RagChatRequest(question="q", conversation_id="bad"))
    assert invalid.value.error_code == "CONVERSATION_ID_INVALID"

    with pytest.raises(AppError) as missing:
        rag.answer(
            RagChatRequest(
                question="q",
                conversation_id="550e8400-e29b-41d4-a716-446655440000",
            )
        )
    assert missing.value.error_code == "CONVERSATION_NOT_FOUND"
    assert retrieval.calls == []
    assert chat.calls == []
    assert repository.list_messages(conversation_id, 100, 0)[1] == 0


def test_no_sources_is_saved_but_generation_failure_is_not(tmp_path):
    app_settings, repository, conversations = build_conversation_service(tmp_path)
    conversation_id = conversations.create_conversation("RAG").conversation_id
    no_sources = FakeEnhancedRetrievalService(
        enhanced_response(candidates=[], results=[])
    )
    response = make_service(
        app_settings=app_settings,
        conversation=conversations,
        retrieval=no_sources,
    ).answer(RagChatRequest(question="unknown", conversation_id=conversation_id))

    assert response.answer == UNABLE_ANSWER
    assert response.saved is True
    assert repository.list_messages(conversation_id, 100, 0)[1] == 2

    failing = make_service(
        app_settings=app_settings,
        conversation=conversations,
        chat=FakeChat(exc=RuntimeError("boom")),
    )
    with pytest.raises(AppError) as error:
        failing.answer(RagChatRequest(question="q", conversation_id=conversation_id))
    assert error.value.error_code == "RAG_ANSWER_GENERATION_FAILED"
    assert repository.list_messages(conversation_id, 100, 0)[1] == 2


def test_save_failure_is_hard_error_and_rolls_back(tmp_path, monkeypatch):
    app_settings, repository, conversations = build_conversation_service(tmp_path)
    conversation_id = conversations.create_conversation("RAG").conversation_id

    def fail(*args, **kwargs):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(repository, "append_rag_turn", fail)
    rag = make_service(app_settings=app_settings, conversation=conversations)

    with pytest.raises(AppError) as error:
        rag.answer(RagChatRequest(question="q", conversation_id=conversation_id))
    assert error.value.error_code == "CONVERSATION_SAVE_FAILED"
    assert repository.list_messages(conversation_id, 100, 0)[1] == 0
    assert repository.get_conversation(conversation_id)["message_count"] == 0
