from types import SimpleNamespace

import pytest

from app.core.config import Settings
from app.services import deepseek_service
from app.services.deepseek_service import (
    DeepSeekAPIError,
    chat_completion,
    create_deepseek_client,
)


class UsageObj:
    def model_dump(self):
        return {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3}


class FakeCompletions:
    def __init__(self, response=None, error=None):
        self.response = response or SimpleNamespace(
            id="resp-1",
            model="deepseek-v4-flash",
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content="ok", reasoning_content="hidden"),
                )
            ],
            usage=UsageObj(),
        )
        self.error = error
        self.kwargs = None

    def create(self, **kwargs):
        self.kwargs = kwargs
        if self.error:
            raise self.error
        return self.response


class FakeClient:
    def __init__(self, completions):
        self.chat = SimpleNamespace(completions=completions)


def settings_with_key(key="sk-test"):
    return Settings(deepseek_api_key=key)


def test_chat_completion_requires_api_key():
    with pytest.raises(DeepSeekAPIError) as exc_info:
        chat_completion([{"role": "user", "content": "hi"}], settings=Settings(deepseek_api_key=None))

    assert exc_info.value.error_code == "DEEPSEEK_API_KEY_MISSING"


def test_chat_completion_validates_messages():
    with pytest.raises(DeepSeekAPIError):
        chat_completion([], settings=settings_with_key())

    with pytest.raises(DeepSeekAPIError):
        chat_completion([{"role": "user", "content": " "}], settings=settings_with_key())


def test_create_client_uses_settings_base_url(monkeypatch):
    created = {}

    class FakeOpenAI:
        def __init__(self, api_key, base_url):
            created["api_key"] = api_key
            created["base_url"] = base_url

    monkeypatch.setattr(deepseek_service, "_openai_client_class", lambda: FakeOpenAI)

    create_deepseek_client(Settings(deepseek_api_key="sk-test", deepseek_base_url="https://example.test"))

    assert created == {"api_key": "sk-test", "base_url": "https://example.test"}


def test_disabled_thinking_omits_thinking_kwargs(monkeypatch):
    completions = FakeCompletions()
    monkeypatch.setattr(
        deepseek_service,
        "create_deepseek_client",
        lambda settings: FakeClient(completions),
    )

    result = chat_completion(
        [{"role": "user", "content": "hi"}],
        settings=settings_with_key(),
        thinking_type="disabled",
    )

    assert completions.kwargs["model"] == "deepseek-v4-flash"
    assert completions.kwargs["stream"] is False
    assert "extra_body" not in completions.kwargs
    assert "reasoning_effort" not in completions.kwargs
    assert "temperature" not in completions.kwargs
    assert "max_tokens" not in completions.kwargs
    assert result.content == "ok"
    assert result.usage == {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3}
    assert not hasattr(result, "reasoning_content")


def test_enabled_thinking_includes_thinking_kwargs(monkeypatch):
    completions = FakeCompletions()
    monkeypatch.setattr(
        deepseek_service,
        "create_deepseek_client",
        lambda settings: FakeClient(completions),
    )

    chat_completion(
        [{"role": "user", "content": "hi"}],
        settings=settings_with_key(),
        temperature=0.2,
        max_tokens=64,
        thinking_type="enabled",
        reasoning_effort="high",
    )

    assert completions.kwargs["temperature"] == 0.2
    assert completions.kwargs["max_tokens"] == 64
    assert completions.kwargs["extra_body"] == {"thinking": {"type": "enabled"}}
    assert completions.kwargs["reasoning_effort"] == "high"


def test_enabled_thinking_without_reasoning_effort_omits_it(monkeypatch):
    completions = FakeCompletions()
    monkeypatch.setattr(
        deepseek_service,
        "create_deepseek_client",
        lambda settings: FakeClient(completions),
    )

    chat_completion(
        [{"role": "user", "content": "hi"}],
        settings=settings_with_key(),
        thinking_type="enabled",
    )

    assert completions.kwargs["extra_body"] == {"thinking": {"type": "enabled"}}
    assert "reasoning_effort" not in completions.kwargs


def test_usage_dict_is_supported(monkeypatch):
    response = SimpleNamespace(
        id="resp-1",
        model="deepseek-v4-pro",
        choices=[SimpleNamespace(message=SimpleNamespace(content="answer"))],
        usage={"total_tokens": 9},
    )
    completions = FakeCompletions(response=response)
    monkeypatch.setattr(
        deepseek_service,
        "create_deepseek_client",
        lambda settings: FakeClient(completions),
    )

    result = chat_completion([{"role": "user", "content": "hi"}], settings=settings_with_key())

    assert result.content == "answer"
    assert result.usage == {"total_tokens": 9}


def test_sdk_error_is_redacted(monkeypatch):
    secret = "sk-real-secret"
    completions = FakeCompletions(error=RuntimeError(f"Authorization Bearer {secret}"))
    monkeypatch.setattr(
        deepseek_service,
        "create_deepseek_client",
        lambda settings: FakeClient(completions),
    )

    with pytest.raises(DeepSeekAPIError) as exc_info:
        chat_completion([{"role": "user", "content": "hi"}], settings=settings_with_key(secret))

    text = exc_info.value.message
    assert secret not in text
    assert "Authorization" not in text
    assert "Bearer" not in text

