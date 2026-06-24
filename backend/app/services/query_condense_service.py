from __future__ import annotations

import re
from typing import Callable

from app.core.config import Settings
from app.core.exceptions import AppError
from app.schemas.query_condense import ChatHistoryMessage, CondenseQueryResponse
from app.services.deepseek_service import DeepSeekChatResult, chat_completion


QUERY_CONDENSE_DISABLED = "QUERY_CONDENSE_DISABLED"
QUERY_CONDENSE_NO_HISTORY = "QUERY_CONDENSE_NO_HISTORY"
QUERY_CONDENSE_API_KEY_MISSING_FALLBACK = "QUERY_CONDENSE_API_KEY_MISSING_FALLBACK"
QUERY_CONDENSE_CALL_FAILED_FALLBACK = "QUERY_CONDENSE_CALL_FAILED_FALLBACK"
QUERY_CONDENSE_EMPTY_OUTPUT_FALLBACK = "QUERY_CONDENSE_EMPTY_OUTPUT_FALLBACK"
QUERY_CONDENSE_OUTPUT_INVALID_FALLBACK = "QUERY_CONDENSE_OUTPUT_INVALID_FALLBACK"
QUERY_CONDENSE_RESPONSE_SHAPE_INVALID_FALLBACK = "QUERY_CONDENSE_RESPONSE_SHAPE_INVALID_FALLBACK"

_SYSTEM_PROMPT = """你是一个检索查询改写器。你的任务是根据对话历史，把用户当前问题改写成一个可以脱离上下文独立理解的检索查询。

严格规则：
1. 只改写问题，不回答问题。
2. 如果当前问题已经可以独立理解，原样返回。
3. 不要添加对话历史中没有出现的新实体、新条件或新事实。
4. 不要编造信息。
5. 不要解释你的改写过程。
6. 不要输出多余前缀，例如“改写后的问题是：”。
7. 只输出一条纯文本查询。
8. 保持用户原问题的语言：中文问题输出中文，英文问题输出英文。
9. 如果历史不足以消解指代，尽量保留原问题，不要猜。
10. 不要回答问题本身。"""

_PREFIX_RE = re.compile(r"^(改写后的问题(?:是)?|独立问题|独立检索查询|Standalone query)[:：]\s*", re.I)
_ANSWER_PREFIXES = ("答案是", "答：", "答:", "Answer:", "The answer is")


ChatCompletionFunc = Callable[..., DeepSeekChatResult]


def dedupe_warnings(warnings: list[str]) -> list[str]:
    return list(dict.fromkeys(warnings))


def build_condense_fallback_response(
    original_question: str,
    enabled: bool,
    warnings: list[str],
) -> CondenseQueryResponse:
    return CondenseQueryResponse(
        original_question=original_question,
        standalone_query=original_question,
        changed=False,
        used_history=False,
        enabled=enabled,
        model=None,
        usage=None,
        warnings=dedupe_warnings(warnings),
    )


class QueryCondenseService:
    def __init__(
        self,
        *,
        settings: Settings,
        chat_completion_func: ChatCompletionFunc = chat_completion,
    ):
        self.settings = settings
        self.chat_completion = chat_completion_func

    def condense(
        self,
        question: str,
        history: list[ChatHistoryMessage],
    ) -> CondenseQueryResponse:
        if not isinstance(question, str) or not question.strip():
            raise AppError("Query condense question cannot be empty.", 400, "QUERY_CONDENSE_QUESTION_EMPTY")

        self._validate_settings()
        enabled = self.settings.query_condense_enabled
        if not enabled:
            return build_condense_fallback_response(question, False, [QUERY_CONDENSE_DISABLED])

        history_messages = self._recent_history(history)
        if not history_messages:
            return build_condense_fallback_response(question, True, [QUERY_CONDENSE_NO_HISTORY])

        if not self._has_api_key():
            return build_condense_fallback_response(question, True, [QUERY_CONDENSE_API_KEY_MISSING_FALLBACK])

        try:
            result = self.chat_completion(
                self._build_messages(question, history_messages),
                settings=self.settings,
                model=self.settings.query_condense_model,
                temperature=self.settings.query_condense_temperature,
                max_tokens=self.settings.query_condense_max_tokens,
                thinking_type="disabled",
                reasoning_effort=None,
            )
        except Exception:
            return build_condense_fallback_response(question, True, [QUERY_CONDENSE_CALL_FAILED_FALLBACK])

        raw_output = getattr(result, "content", None)
        if raw_output is None:
            return build_condense_fallback_response(question, True, [QUERY_CONDENSE_RESPONSE_SHAPE_INVALID_FALLBACK])

        standalone_query = self._clean_output(str(raw_output))
        if not standalone_query:
            return build_condense_fallback_response(question, True, [QUERY_CONDENSE_EMPTY_OUTPUT_FALLBACK])
        if not self._is_valid_output(standalone_query):
            return build_condense_fallback_response(question, True, [QUERY_CONDENSE_OUTPUT_INVALID_FALLBACK])

        return CondenseQueryResponse(
            original_question=question,
            standalone_query=standalone_query,
            changed=standalone_query.strip() != question.strip(),
            used_history=True,
            enabled=True,
            model=self.settings.query_condense_model,
            usage=getattr(result, "usage", None),
            warnings=[],
        )

    def _validate_settings(self) -> None:
        if not (0 <= self.settings.query_condense_history_turns <= 20):
            raise AppError(
                "query_condense_history_turns must be between 0 and 20.",
                400,
                "QUERY_CONDENSE_HISTORY_TURNS_OUT_OF_RANGE",
            )
        if not (0 <= self.settings.query_condense_temperature <= 2):
            raise AppError(
                "query_condense_temperature must be between 0 and 2.",
                400,
                "QUERY_CONDENSE_TEMPERATURE_OUT_OF_RANGE",
            )
        if not (1 <= self.settings.query_condense_max_tokens <= 1024):
            raise AppError(
                "query_condense_max_tokens must be between 1 and 1024.",
                400,
                "QUERY_CONDENSE_MAX_TOKENS_OUT_OF_RANGE",
            )

    def _recent_history(self, history: list[ChatHistoryMessage]) -> list[ChatHistoryMessage]:
        valid = [message for message in history if message.content.strip()]
        turns = self.settings.query_condense_history_turns
        return valid[-2 * turns :] if turns else []

    def _has_api_key(self) -> bool:
        return bool(
            self.settings.deepseek_api_key
            and self.settings.deepseek_api_key.get_secret_value().strip()
        )

    def _build_messages(
        self,
        question: str,
        history: list[ChatHistoryMessage],
    ) -> list[dict[str, str]]:
        history_text = "\n".join(
            f"{'User' if message.role == 'user' else 'Assistant'}: {message.content.strip()}"
            for message in history
        )
        user_prompt = f"对话历史：\n{history_text}\n\n当前问题：\n{question}\n\n请输出独立检索查询："
        return [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]

    def _clean_output(self, output: str) -> str:
        value = output.strip().strip('"\'“”‘’')
        return _PREFIX_RE.sub("", value).strip()

    def _is_valid_output(self, value: str) -> bool:
        if len(value) > 1000:
            return False
        if "```" in value:
            return False
        stripped = value.strip()
        if (stripped.startswith("{") and stripped.endswith("}")) or (stripped.startswith("[") and stripped.endswith("]")):
            return False
        if any(stripped.startswith(prefix) for prefix in _ANSWER_PREFIXES):
            return False
        lines = [line.strip() for line in stripped.splitlines() if line.strip()]
        if len(lines) > 1:
            return False
        if re.match(r"^\d+[.、)]", stripped):
            return False
        if "严格规则" in stripped or "system prompt" in stripped.lower():
            return False
        return True
