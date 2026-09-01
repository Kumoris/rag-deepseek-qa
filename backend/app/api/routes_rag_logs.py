from __future__ import annotations

from fastapi import APIRouter, Depends, Query

from app.core.config import Settings, get_settings
from app.core.exceptions import AppError
from app.schemas.rag_log import RagLogListResponse, RagLogRecord
from app.services.rag_log_service import RagLogService


router = APIRouter(prefix="/api/logs/rag", tags=["rag-logs"])


def get_rag_log_service(
    settings: Settings = Depends(get_settings),
) -> RagLogService:
    return RagLogService(settings)


def require_rag_logs_api(settings: Settings = Depends(get_settings)) -> None:
    if not settings.rag_logs_api_enabled:
        raise AppError(
            "RAG logs API is disabled.",
            404,
            "RAG_LOGS_API_DISABLED",
        )


@router.get("", response_model=RagLogListResponse)
def list_rag_logs(
    limit: int | None = Query(default=None, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    _: None = Depends(require_rag_logs_api),
    service: RagLogService = Depends(get_rag_log_service),
) -> RagLogListResponse:
    return service.list_logs(limit, offset)


@router.get("/{log_id}", response_model=RagLogRecord)
def get_rag_log(
    log_id: str,
    _: None = Depends(require_rag_logs_api),
    service: RagLogService = Depends(get_rag_log_service),
) -> RagLogRecord:
    return service.get_log(log_id)
