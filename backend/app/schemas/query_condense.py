from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class ChatHistoryMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1, max_length=8000)


class CondenseQueryResponse(BaseModel):
    original_question: str
    standalone_query: str
    changed: bool
    used_history: bool
    enabled: bool
    model: str | None = None
    usage: dict[str, Any] | None = None
    warnings: list[str] = Field(default_factory=list)
