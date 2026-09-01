from pydantic import SecretStr

from app.core.config import get_settings
from app.schemas.config import PublicConfigResponse
from fastapi import APIRouter


router = APIRouter(prefix="/api", tags=["config"])


def has_secret(value: SecretStr | None) -> bool:
    return bool(value and value.get_secret_value().strip())


@router.get("/version")
def get_version() -> dict[str, str]:
    settings = get_settings()
    return {
        "app_name": settings.app_name,
        "version": settings.app_version,
        "env": settings.env,
    }


@router.get("/config/public", response_model=PublicConfigResponse)
def get_public_config() -> PublicConfigResponse:
    settings = get_settings()
    return PublicConfigResponse(
        app_name=settings.app_name,
        app_version=settings.app_version,
        env=settings.env,
        deepseek_api_docs_url=settings.deepseek_api_docs_url,
        chat_model=settings.deepseek_chat_model,
        embedding_model=settings.embedding_model,
        reranker_model=settings.reranker_model,
        max_upload_size_mb=settings.max_upload_size_mb,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        retrieval_top_n=settings.retrieval_top_n,
        rerank_top_k=settings.rerank_top_k,
        rerank_enabled=settings.rerank_enabled,
        query_condense_enabled=settings.query_condense_enabled,
        query_condense_history_turns=settings.query_condense_history_turns,
        query_condense_model=settings.query_condense_model,
        has_deepseek_api_key=has_secret(settings.deepseek_api_key),
        rag_log_content_enabled=settings.rag_log_content_enabled,
        rag_logs_api_enabled=settings.rag_logs_api_enabled,
        rag_allow_unsafe_sources=settings.rag_allow_unsafe_sources,
        rag_require_valid_citations=settings.rag_require_valid_citations,
        retrieval_max_distance=settings.retrieval_max_distance,
        rerank_min_score=settings.rerank_min_score,
    )
