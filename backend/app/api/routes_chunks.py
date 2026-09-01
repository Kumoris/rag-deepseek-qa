from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter, Depends

from app.api.routes_documents import get_document_settings, get_document_store
from app.api.routes_indexing import get_vector_index_service
from app.api.routes_parse import get_parsed_store
from app.core.config import Settings
from app.core.exceptions import AppError
from app.schemas.chunk import ChunkDocumentResponse, ChunkedDocument
from app.services.chunk_store import ChunkStore
from app.services.chunking_service import chunk_parsed_document
from app.services.document_store import DocumentStore
from app.services.parsed_store import ParsedDocumentStore
from app.services.vector_index_service import VectorIndexService
from app.utils.id_utils import validate_document_id


router = APIRouter(prefix="/api/documents", tags=["documents"])


def get_chunk_store(settings: Settings = Depends(get_document_settings)) -> ChunkStore:
    return ChunkStore(settings.chunks_path)


@router.post("/{document_id}/chunk", response_model=ChunkDocumentResponse)
def chunk_document(
    document_id: str,
    settings: Settings = Depends(get_document_settings),
    document_store: DocumentStore = Depends(get_document_store),
    parsed_store: ParsedDocumentStore = Depends(get_parsed_store),
    chunk_store: ChunkStore = Depends(get_chunk_store),
    index_service: VectorIndexService = Depends(get_vector_index_service),
) -> ChunkDocumentResponse:
    validate_document_id(document_id)
    document = document_store.get_document(document_id)
    if document is None:
        raise AppError(
            message="Document not found.",
            status_code=404,
            error_code="DOCUMENT_NOT_FOUND",
        )

    try:
        parsed = parsed_store.load_parsed_document(document_id)
        if parsed is None:
            raise AppError(
                message="Parsed document not found.",
                status_code=404,
                error_code="PARSED_DOCUMENT_NOT_FOUND",
            )
        if parsed.status != "parsed":
            raise AppError(
                message="Document is not parsed.",
                status_code=409,
                error_code="DOCUMENT_NOT_PARSED",
            )

        chunked = chunk_parsed_document(
            parsed_document=parsed,
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )
        if document.status == "indexed" or document.vector_collection:
            index_service.invalidate_document_index(document_id, fallback_status="parsed")
        chunk_store.save_chunked_document(chunked)
        chunk_file = f"{document_id}.json"
        document_store.update_document(
            document_id,
            {
                "status": "chunked",
                "chunk_file": chunk_file,
                "chunked_at": datetime.now(timezone.utc).isoformat(),
                "chunk_count": chunked.chunk_count,
                "chunk_size": chunked.chunk_size,
                "chunk_overlap": chunked.chunk_overlap,
                "chunk_error": None,
                "parse_error": None,
                "indexed_at": None,
                "indexed_chunk_count": None,
                "embedding_model": None,
                "embedding_dimension": None,
                "vector_collection": None,
                "index_error": None,
            },
        )
    except AppError as exc:
        document_store.update_document(
            document_id,
            {"chunk_error": exc.error_code},
        )
        raise

    return ChunkDocumentResponse(
        document_id=document_id,
        status="chunked",
        chunk_count=chunked.chunk_count,
        chunk_file=chunk_file,
        chunk_size=chunked.chunk_size,
        chunk_overlap=chunked.chunk_overlap,
    )


@router.get("/{document_id}/chunks", response_model=ChunkedDocument)
def get_chunks(
    document_id: str,
    chunk_store: ChunkStore = Depends(get_chunk_store),
) -> ChunkedDocument:
    chunked = chunk_store.load_chunked_document(document_id)
    if chunked is None:
        raise AppError(
            message="Chunks not found.",
            status_code=404,
            error_code="CHUNKS_NOT_FOUND",
        )
    return chunked
