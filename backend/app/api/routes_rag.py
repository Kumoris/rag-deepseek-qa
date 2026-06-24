from __future__ import annotations

from fastapi import APIRouter, Depends
from starlette.concurrency import run_in_threadpool

from app.api.routes_conversations import get_conversation_service
from app.core.config import Settings, get_settings
from app.schemas.rag import RagChatRequest, RagChatResponse
from app.services.chroma_service import ChromaService, get_chroma_service
from app.services.conversation_service import ConversationService
from app.services.embedding_service import EmbeddingService, get_embedding_service
from app.services.enhanced_retrieval_service import EnhancedRetrievalService
from app.services.query_condense_service import QueryCondenseService
from app.services.rag_answer_service import RagAnswerService
from app.services.rag_log_service import RagLogService
from app.services.reranker_service import RerankerService, get_reranker_service
from app.services.retrieval_service import RetrievalService


router = APIRouter(prefix="/api/chat", tags=["rag"])


def get_rag_settings() -> Settings:
    return get_settings()


def get_rag_embedding_service(settings: Settings = Depends(get_rag_settings)) -> EmbeddingService:
    return get_embedding_service(settings)


def get_rag_chroma_service(settings: Settings = Depends(get_rag_settings)) -> ChromaService:
    return get_chroma_service(settings)


def get_rag_reranker_service(settings: Settings = Depends(get_rag_settings)) -> RerankerService:
    return get_reranker_service(settings)


def get_rag_retrieval_service(
    settings: Settings = Depends(get_rag_settings),
    embedding_service: EmbeddingService = Depends(get_rag_embedding_service),
    chroma_service: ChromaService = Depends(get_rag_chroma_service),
) -> RetrievalService:
    return RetrievalService(settings=settings, embedding_service=embedding_service, chroma_service=chroma_service)


def get_rag_enhanced_retrieval_service(
    settings: Settings = Depends(get_rag_settings),
    retrieval_service: RetrievalService = Depends(get_rag_retrieval_service),
    reranker_service: RerankerService = Depends(get_rag_reranker_service),
) -> EnhancedRetrievalService:
    return EnhancedRetrievalService(
        settings=settings,
        retrieval_service=retrieval_service,
        reranker_service=reranker_service,
    )


def get_rag_query_condense_service(settings: Settings = Depends(get_rag_settings)) -> QueryCondenseService:
    return QueryCondenseService(settings=settings)


def get_rag_log_service(settings: Settings = Depends(get_rag_settings)) -> RagLogService:
    return RagLogService(settings)


def get_rag_answer_service(
    settings: Settings = Depends(get_rag_settings),
    query_condense_service: QueryCondenseService = Depends(get_rag_query_condense_service),
    enhanced_retrieval_service: EnhancedRetrievalService = Depends(get_rag_enhanced_retrieval_service),
    conversation_service: ConversationService = Depends(get_conversation_service),
    rag_log_service: RagLogService = Depends(get_rag_log_service),
) -> RagAnswerService:
    return RagAnswerService(
        settings=settings,
        query_condense_service=query_condense_service,
        enhanced_retrieval_service=enhanced_retrieval_service,
        conversation_service=conversation_service,
        rag_log_service=rag_log_service,
    )


@router.post("/rag", response_model=RagChatResponse)
async def chat_rag(
    request: RagChatRequest,
    rag_answer_service: RagAnswerService = Depends(get_rag_answer_service),
) -> RagChatResponse:
    return await run_in_threadpool(rag_answer_service.answer, request)

