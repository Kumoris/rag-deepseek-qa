from __future__ import annotations

from fastapi import APIRouter, Depends
from starlette.concurrency import run_in_threadpool

from app.api.routes_documents import get_document_settings, get_document_store
from app.core.config import Settings
from app.schemas.indexing import (
    DeleteDocumentIndexResponse,
    IndexDocumentResponse,
    IndexedDocumentsResponse,
)
from app.services.chroma_service import ChromaService, get_chroma_service
from app.services.document_store import DocumentStore
from app.services.embedding_service import EmbeddingService, get_embedding_service
from app.services.vector_index_service import VectorIndexService


router = APIRouter(prefix="/api/documents", tags=["documents"])


def get_index_chroma_service(
    settings: Settings = Depends(get_document_settings),
) -> ChromaService:
    return get_chroma_service(settings)


def get_index_embedding_service(
    settings: Settings = Depends(get_document_settings),
) -> EmbeddingService:
    return get_embedding_service(settings)


def get_vector_index_service(
    settings: Settings = Depends(get_document_settings),
    document_store: DocumentStore = Depends(get_document_store),
    embedding_service: EmbeddingService = Depends(get_index_embedding_service),
    chroma_service: ChromaService = Depends(get_index_chroma_service),
) -> VectorIndexService:
    return VectorIndexService(
        settings=settings,
        document_store=document_store,
        embedding_service=embedding_service,
        chroma_service=chroma_service,
    )


@router.get("/indexed", response_model=IndexedDocumentsResponse)
async def list_indexed_documents(
    index_service: VectorIndexService = Depends(get_vector_index_service),
) -> IndexedDocumentsResponse:
    return await run_in_threadpool(index_service.list_indexed_documents)


@router.post("/{document_id}/index", response_model=IndexDocumentResponse)
async def index_document(
    document_id: str,
    index_service: VectorIndexService = Depends(get_vector_index_service),
) -> IndexDocumentResponse:
    return await run_in_threadpool(index_service.index_document, document_id)


@router.delete("/{document_id}/index", response_model=DeleteDocumentIndexResponse)
async def delete_document_index(
    document_id: str,
    index_service: VectorIndexService = Depends(get_vector_index_service),
) -> DeleteDocumentIndexResponse:
    return await run_in_threadpool(index_service.delete_document_index, document_id)
