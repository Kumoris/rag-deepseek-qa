from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from app.core.config import Settings, get_settings
from app.core.exceptions import AppError, redact_sensitive_text


_ALLOWED_ROLES = {"system", "user", "assistant"}
_ALLOWED_THINKING_TYPES = {"enabled", "disabled"}
_ALLOWED_REASONING_EFFORTS = {"high", "max", "low", "medium", "xhigh"}


@dataclass
class DeepSeekChatResult:
    content: str
    usage: dict[str, Any] | None


class DeepSeekAPIError(AppError):
    def __init__(
        self,
        message: str,
        status_code: int = 502,
        error_code: str = "DEEPSEEK_API_ERROR",
        sensitive_values: list[str | None] | None = None,
    ):
        super().__init__(
            message=redact_sensitive_text(message, sensitive_values),
            status_code=status_code,
            error_code=error_code,
        )


def get_deepseek_api_key(settings: Settings) -> str:
    if settings.deepseek_api_key is None:
        raise DeepSeekAPIError(
            message="DEEPSEEK_API_KEY is not configured.",
            status_code=500,
            error_code="DEEPSEEK_API_KEY_MISSING",
        )

    key = settings.deepseek_api_key.get_secret_value().strip()
    if not key:
        raise DeepSeekAPIError(
            message="DEEPSEEK_API_KEY is empty.",
            status_code=500,
            error_code="DEEPSEEK_API_KEY_MISSING",
        )

    return key


def _openai_client_class():
    from openai import OpenAI

    return OpenAI


def create_deepseek_client(settings: Settings):
    api_key = get_deepseek_api_key(settings)
    return _openai_client_class()(api_key=api_key, base_url=settings.deepseek_base_url)


def _validate_messages(messages: list[dict[str, str]]) -> None:
    if not messages:
        raise DeepSeekAPIError("messages must not be empty.", status_code=400)

    for message in messages:
        role = message.get("role")
        content = message.get("content")

        if role not in _ALLOWED_ROLES:
            raise DeepSeekAPIError("message role is invalid.", status_code=400)

        if content is None or not content.strip():
            raise DeepSeekAPIError("message content must not be empty.", status_code=400)


def _get(value: Any, name: str, default: Any = None) -> Any:
    if isinstance(value, dict):
        return value.get(name, default)
    return getattr(value, name, default)


def _usage_to_dict(usage: Any) -> dict[str, Any] | None:
    if usage is None:
        return None
    if isinstance(usage, dict):
        return usage
    if hasattr(usage, "model_dump"):
        return usage.model_dump()
    return dict(usage)


def chat_completion(
    messages: list[dict[str, str]],
    *,
    settings: Settings | None = None,
    model: str | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
    thinking_type: str | None = None,
    reasoning_effort: str | None = None,
) -> DeepSeekChatResult:
    settings = settings or get_settings()
    model = model or settings.deepseek_chat_model
    thinking_type = thinking_type or settings.deepseek_thinking_type

    _validate_messages(messages)

    if temperature is not None and not 0 <= temperature <= 2:
        raise DeepSeekAPIError("temperature must be between 0 and 2.", status_code=400)
    if max_tokens is not None and max_tokens <= 0:
        raise DeepSeekAPIError("max_tokens must be greater than 0.", status_code=400)
    if thinking_type not in _ALLOWED_THINKING_TYPES:
        raise DeepSeekAPIError("thinking_type is invalid.", status_code=400)
    if reasoning_effort is not None and reasoning_effort not in _ALLOWED_REASONING_EFFORTS:
        raise DeepSeekAPIError("reasoning_effort is invalid.", status_code=400)

    request_kwargs: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": False,
    }

    if temperature is not None:
        request_kwargs["temperature"] = temperature
    if max_tokens is not None:
        request_kwargs["max_tokens"] = max_tokens
    if thinking_type == "enabled":
        request_kwargs["extra_body"] = {"thinking": {"type": "enabled"}}
        if reasoning_effort:
            request_kwargs["reasoning_effort"] = reasoning_effort

    api_key = settings.deepseek_api_key.get_secret_value() if settings.deepseek_api_key else None

    try:
        client = create_deepseek_client(settings)
        response = client.chat.completions.create(**request_kwargs)
    except DeepSeekAPIError:
        raise
    except Exception as exc:
        raise DeepSeekAPIError(
            message=f"Failed to call DeepSeek API. Detail: {exc}",
            sensitive_values=[api_key],
        ) from exc

    choices = _get(response, "choices")
    if not choices:
        raise DeepSeekAPIError("DeepSeek API returned no choices.")

    choice = choices[0]
    message = _get(choice, "message")
    content = _get(message, "content") if message is not None else None
    if content is None:
        raise DeepSeekAPIError("DeepSeek API returned empty message content.")

    return DeepSeekChatResult(
        content=content,
        usage=_usage_to_dict(_get(response, "usage")),
    )
