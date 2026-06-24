from __future__ import annotations

from collections.abc import Iterable

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.core.config import Settings


class AppError(Exception):
    def __init__(
        self,
        message: str,
        status_code: int = 500,
        error_code: str = "APP_ERROR",
    ):
        self.message = message
        self.status_code = status_code
        self.error_code = error_code
        super().__init__(message)


def redact_sensitive_text(
    text: str,
    sensitive_values: Iterable[str | None] | None = None,
) -> str:
    redacted = text

    for token in ("Authorization", "Bearer"):
        redacted = redacted.replace(token, "[REDACTED]")

    if sensitive_values:
        for value in sensitive_values:
            if value and value.strip():
                redacted = redacted.replace(value, "[REDACTED]")

    return redacted


def _deepseek_secret_value(settings: Settings) -> str | None:
    if not settings.deepseek_api_key:
        return None

    secret_value = settings.deepseek_api_key.get_secret_value().strip()
    return secret_value or None


def register_exception_handlers(app: FastAPI, settings: Settings) -> None:
    sensitive_values = [_deepseek_secret_value(settings)]

    @app.exception_handler(AppError)
    async def app_error_handler(request: Request, exc: AppError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "error_code": exc.error_code,
                "message": redact_sensitive_text(exc.message, sensitive_values),
            },
        )

    @app.exception_handler(Exception)
    async def generic_error_handler(request: Request, exc: Exception) -> JSONResponse:
        detail = "Internal server error"
        if settings.env == "development":
            detail = redact_sensitive_text(str(exc), sensitive_values)

        return JSONResponse(
            status_code=500,
            content={
                "error_code": "INTERNAL_SERVER_ERROR",
                "message": "Internal server error",
                "detail": detail,
            },
        )
