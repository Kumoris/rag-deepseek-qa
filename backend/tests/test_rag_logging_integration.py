import pytest

from app.core.exceptions import AppError
from app.schemas.rag import RagChatRequest
from app.services.rag_log_service import RAG_LOG_WRITE_FAILED
from tests.test_rag_answer_service import FakeChat, make_service
from tests.test_rag_conversation_persistence import build_conversation_service


class FakeLogService:
    def __init__(self, fail=False):
        self.fail = fail
        self.calls = []

    def write(self, response, retrieval):
        self.calls.append((response, retrieval))
        if self.fail:
            raise OSError("disk unavailable")


def test_success_logs_once_and_write_failure_only_warns():
    successful_log = FakeLogService()
    response = make_service(rag_log=successful_log).answer(
        RagChatRequest(question="q", use_query_condense=False)
    )
    failed_response = make_service(rag_log=FakeLogService(fail=True)).answer(
        RagChatRequest(question="q", use_query_condense=False)
    )

    assert len(successful_log.calls) == 1
    assert successful_log.calls[0][0].warnings == response.warnings
    assert RAG_LOG_WRITE_FAILED in failed_response.warnings


def test_rag_app_error_does_not_write_success_log():
    log = FakeLogService()
    service = make_service(chat=FakeChat(exc=RuntimeError("boom")), rag_log=log)

    with pytest.raises(AppError):
        service.answer(RagChatRequest(question="q", use_query_condense=False))

    assert log.calls == []


def test_log_failure_does_not_rollback_saved_conversation(tmp_path):
    app_settings, repository, conversations = build_conversation_service(tmp_path)
    conversation_id = conversations.create_conversation("RAG").conversation_id
    response = make_service(
        app_settings=app_settings,
        conversation=conversations,
        rag_log=FakeLogService(fail=True),
    ).answer(
        RagChatRequest(
            question="q",
            conversation_id=conversation_id,
            use_query_condense=False,
        )
    )

    assert response.saved is True
    assert RAG_LOG_WRITE_FAILED in response.warnings
    assert repository.list_messages(conversation_id, 100, 0)[1] == 2


def test_conversation_save_failure_does_not_write_log(tmp_path, monkeypatch):
    app_settings, _, conversations = build_conversation_service(tmp_path)
    conversation_id = conversations.create_conversation("RAG").conversation_id
    log = FakeLogService()

    def fail(*args, **kwargs):
        raise AppError("save failed", 500, "CONVERSATION_SAVE_FAILED")

    monkeypatch.setattr(conversations, "save_rag_turn", fail)
    service = make_service(
        app_settings=app_settings,
        conversation=conversations,
        rag_log=log,
    )

    with pytest.raises(AppError):
        service.answer(
            RagChatRequest(
                question="q",
                conversation_id=conversation_id,
                use_query_condense=False,
            )
        )

    assert log.calls == []
