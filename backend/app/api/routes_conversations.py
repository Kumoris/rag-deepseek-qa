from __future__ import annotations

from fastapi import APIRouter, Depends, Query
from starlette.concurrency import run_in_threadpool

from app.core.config import Settings, get_settings
from app.schemas.conversation import (
    ConversationListResponse,
    ConversationMessagesResponse,
    ConversationSummary,
    CreateConversationRequest,
    DeleteConversationResponse,
)
from app.services.conversation_repository import ConversationRepository
from app.services.conversation_service import ConversationService


router = APIRouter(prefix="/api/conversations", tags=["conversations"])


def get_conversation_settings() -> Settings:
    return get_settings()


def get_conversation_repository(
    settings: Settings = Depends(get_conversation_settings),
) -> ConversationRepository:
    return ConversationRepository(settings.conversation_db_file)


def get_conversation_service(
    settings: Settings = Depends(get_conversation_settings),
    repository: ConversationRepository = Depends(get_conversation_repository),
) -> ConversationService:
    return ConversationService(settings, repository)


@router.post("", response_model=ConversationSummary, status_code=201)
async def create_conversation(
    request: CreateConversationRequest,
    service: ConversationService = Depends(get_conversation_service),
) -> ConversationSummary:
    return await run_in_threadpool(service.create_conversation, request.title)


@router.get("", response_model=ConversationListResponse)
async def list_conversations(
    limit: int | None = Query(default=None, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    service: ConversationService = Depends(get_conversation_service),
) -> ConversationListResponse:
    return await run_in_threadpool(service.list_conversations, limit, offset)


@router.get("/{conversation_id}", response_model=ConversationSummary)
async def get_conversation(
    conversation_id: str,
    service: ConversationService = Depends(get_conversation_service),
) -> ConversationSummary:
    return await run_in_threadpool(service.get_conversation, conversation_id)


@router.delete("/{conversation_id}", response_model=DeleteConversationResponse)
async def delete_conversation(
    conversation_id: str,
    service: ConversationService = Depends(get_conversation_service),
) -> DeleteConversationResponse:
    return await run_in_threadpool(service.delete_conversation, conversation_id)


@router.get("/{conversation_id}/messages", response_model=ConversationMessagesResponse)
async def list_conversation_messages(
    conversation_id: str,
    limit: int | None = Query(default=None, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    service: ConversationService = Depends(get_conversation_service),
) -> ConversationMessagesResponse:
    return await run_in_threadpool(
        service.list_messages,
        conversation_id,
        limit,
        offset,
    )
