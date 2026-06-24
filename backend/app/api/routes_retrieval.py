from __future__ import annotations

from fastapi import APIRouter, Depends
from starlette.concurrency import run_in_threadpool

from app.core.config import Settings, get_settings
from app.schemas.retrieval import EnhancedRetrievalSearchRequest, EnhancedRetrievalSearchResponse
from app.services.chroma_service import ChromaService, get_chroma_service
from app.services.embedding_service import EmbeddingService, get_embedding_service
from app.services.enhanced_retrieval_service import EnhancedRetrievalService
from app.services.reranker_service import RerankerService, get_reranker_service
from app.services.retrieval_service import RetrievalService


router = APIRouter(prefix="/api/retrieval", tags=["retrieval"])


def get_retrieval_settings() -> Settings:
    return get_settings()


def get_retrieval_embedding_service(
    settings: Settings = Depends(get_retrieval_settings),
) -> EmbeddingService:
    return get_embedding_service(settings)


def get_retrieval_chroma_service(
    settings: Settings = Depends(get_retrieval_settings),
) -> ChromaService:
    return get_chroma_service(settings)


def get_retrieval_reranker_service(
    settings: Settings = Depends(get_retrieval_settings),
) -> RerankerService:
    return get_reranker_service(settings)


def get_retrieval_service(
    settings: Settings = Depends(get_retrieval_settings),
    embedding_service: EmbeddingService = Depends(get_retrieval_embedding_service),
    chroma_service: ChromaService = Depends(get_retrieval_chroma_service),
) -> RetrievalService:
    return RetrievalService(
        settings=settings,
        embedding_service=embedding_service,
        chroma_service=chroma_service,
    )


def get_enhanced_retrieval_service(
    settings: Settings = Depends(get_retrieval_settings),
    retrieval_service: RetrievalService = Depends(get_retrieval_service),
    reranker_service: RerankerService = Depends(get_retrieval_reranker_service),
) -> EnhancedRetrievalService:
    return EnhancedRetrievalService(
        settings=settings,
        retrieval_service=retrieval_service,
        reranker_service=reranker_service,
    )


@router.post("/search", response_model=EnhancedRetrievalSearchResponse)
async def search_retrieval(
    request: EnhancedRetrievalSearchRequest,
    enhanced_retrieval_service: EnhancedRetrievalService = Depends(get_enhanced_retrieval_service),
) -> EnhancedRetrievalSearchResponse:
    return await run_in_threadpool(enhanced_retrieval_service.search, request)
