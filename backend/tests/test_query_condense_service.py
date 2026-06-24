from __future__ import annotations

from dataclasses import dataclass

import pytest

from app.core.config import Settings
from app.core.exceptions import AppError
from app.schemas.query_condense import ChatHistoryMessage
from app.services.query_condense_service import (
    QUERY_CONDENSE_API_KEY_MISSING_FALLBACK,
    QUERY_CONDENSE_CALL_FAILED_FALLBACK,
    QUERY_CONDENSE_DISABLED,
    QUERY_CONDENSE_EMPTY_OUTPUT_FALLBACK,
    QUERY_CONDENSE_NO_HISTORY,
    QUERY_CONDENSE_OUTPUT_INVALID_FALLBACK,
    QUERY_CONDENSE_RESPONSE_SHAPE_INVALID_FALLBACK,
    QueryCondenseService,
)


@dataclass
class FakeChatResult:
    content: str | None
    usage: dict | None = None


class FakeChat:
    def __init__(self, result=None, exc=None):
        self.result = result if result is not None else FakeChatResult("RAG 有什么优点？", {"total_tokens": 12})
        self.exc = exc
        self.calls = []

    def __call__(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        if self.exc:
            raise self.exc
        return self.result


def settings(**kwargs) -> Settings:
    defaults = {
        "upload_dir": "C:/tmp/uploads",
        "parsed_dir": "C:/tmp/parsed",
        "chunks_dir": "C:/tmp/chunks",
        "chroma_persist_dir": "C:/tmp/chroma",
        "documents_metadata_path": "C:/tmp/documents/metadata.json",
        "deepseek_api_key": "test-key",
    }
    defaults.update(kwargs)
    return Settings(**defaults)


def history(*contents) -> list[ChatHistoryMessage]:
    roles = ["user", "assistant"] * 10
    return [ChatHistoryMessage(role=roles[index], content=content) for index, content in enumerate(contents)]


def test_blank_question_raises_app_error():
    service = QueryCondenseService(settings=settings(), chat_completion_func=FakeChat())

    with pytest.raises(AppError) as exc:
        service.condense("   ", [])

    assert exc.value.error_code == "QUERY_CONDENSE_QUESTION_EMPTY"


def test_no_history_and_disabled_do_not_call_deepseek():
    fake = FakeChat()
    service = QueryCondenseService(settings=settings(), chat_completion_func=fake)

    no_history = service.condense("RAG 有什么优点？", [])

    assert no_history.standalone_query == "RAG 有什么优点？"
    assert no_history.changed is False
    assert no_history.used_history is False
    assert no_history.model is None
    assert no_history.warnings == [QUERY_CONDENSE_NO_HISTORY]
    assert fake.calls == []

    disabled = QueryCondenseService(
        settings=settings(query_condense_enabled=False),
        chat_completion_func=fake,
    ).condense("它有什么优点？", history("RAG 是什么？"))

    assert disabled.enabled is False
    assert disabled.used_history is False
    assert disabled.warnings == [QUERY_CONDENSE_DISABLED]
    assert fake.calls == []


def test_success_uses_query_condense_settings_and_recent_history():
    fake = FakeChat()
    service = QueryCondenseService(
        settings=settings(query_condense_history_turns=1, query_condense_temperature=0.0, query_condense_max_tokens=123),
        chat_completion_func=fake,
    )

    response = service.condense("它有什么优点？", history("old user", "old assistant", "RAG 是什么？", "RAG 是检索增强生成。"))

    assert response.standalone_query == "RAG 有什么优点？"
    assert response.changed is True
    assert response.used_history is True
    assert response.enabled is True
    assert response.model == "deepseek-v4-flash"
    assert response.usage == {"total_tokens": 12}
    messages, kwargs = fake.calls[0]
    assert kwargs["model"] == "deepseek-v4-flash"
    assert kwargs["temperature"] == 0.0
    assert kwargs["max_tokens"] == 123
    assert kwargs["thinking_type"] == "disabled"
    assert kwargs["reasoning_effort"] is None
    assert "old user" not in messages[1]["content"]
    assert "RAG 是什么？" in messages[1]["content"]


def test_used_history_true_changed_false_is_valid_without_warning():
    fake = FakeChat(FakeChatResult("RAG 有什么优点？"))
    service = QueryCondenseService(settings=settings(), chat_completion_func=fake)

    response = service.condense("RAG 有什么优点？", history("RAG 是什么？", "RAG 是检索增强生成。"))

    assert response.used_history is True
    assert response.changed is False
    assert response.warnings == []


def test_missing_key_call_failed_empty_shape_and_invalid_output_fallbacks():
    missing_key = QueryCondenseService(settings=settings(deepseek_api_key=""), chat_completion_func=FakeChat())
    assert missing_key.condense("它呢？", history("RAG 是什么？")).warnings == [QUERY_CONDENSE_API_KEY_MISSING_FALLBACK]

    failed = QueryCondenseService(settings=settings(), chat_completion_func=FakeChat(exc=RuntimeError("boom")))
    assert failed.condense("它呢？", history("RAG 是什么？")).warnings == [QUERY_CONDENSE_CALL_FAILED_FALLBACK]

    empty = QueryCondenseService(settings=settings(), chat_completion_func=FakeChat(FakeChatResult("   ")))
    assert empty.condense("它呢？", history("RAG 是什么？")).warnings == [QUERY_CONDENSE_EMPTY_OUTPUT_FALLBACK]

    shape = QueryCondenseService(settings=settings(), chat_completion_func=FakeChat(result=object()))
    assert shape.condense("它呢？", history("RAG 是什么？")).warnings == [QUERY_CONDENSE_RESPONSE_SHAPE_INVALID_FALLBACK]

    invalid = QueryCondenseService(settings=settings(), chat_completion_func=FakeChat(FakeChatResult("答案是 RAG 很有用。")))
    assert invalid.condense("它呢？", history("RAG 是什么？")).warnings == [QUERY_CONDENSE_OUTPUT_INVALID_FALLBACK]


def test_output_prefix_is_cleaned():
    fake = FakeChat(FakeChatResult("改写后的问题：RAG 有什么优点？"))
    service = QueryCondenseService(settings=settings(), chat_completion_func=fake)

    response = service.condense("它有什么优点？", history("RAG 是什么？"))

    assert response.standalone_query == "RAG 有什么优点？"


def test_bad_settings_raise_app_error():
    for bad_settings, code in [
        (settings().model_copy(update={"query_condense_history_turns": 21}), "QUERY_CONDENSE_HISTORY_TURNS_OUT_OF_RANGE"),
        (settings().model_copy(update={"query_condense_temperature": 3.0}), "QUERY_CONDENSE_TEMPERATURE_OUT_OF_RANGE"),
        (settings().model_copy(update={"query_condense_max_tokens": 2048}), "QUERY_CONDENSE_MAX_TOKENS_OUT_OF_RANGE"),
    ]:
        service = QueryCondenseService(settings=bad_settings, chat_completion_func=FakeChat())
        with pytest.raises(AppError) as exc:
            service.condense("q", history("h"))
        assert exc.value.error_code == code
