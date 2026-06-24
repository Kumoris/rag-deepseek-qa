from __future__ import annotations

from datetime import datetime, timezone
from uuid import uuid4

from fastapi import APIRouter, Depends, File, UploadFile

from app.core.config import Settings, get_settings
from app.core.exceptions import AppError
from app.schemas.document import (
    DocumentDeleteResponse,
    DocumentListResponse,
    DocumentMetadata,
    DocumentResponse,
)
from app.services.chunk_store import ChunkStore
from app.services.chroma_service import ChromaService, get_chroma_service
from app.services.document_store import DocumentStore
from app.services.file_service import save_upload_file
from app.services.parsed_store import ParsedDocumentStore
from app.utils.file_utils import ensure_safe_path
from app.utils.id_utils import validate_document_id


router = APIRouter(prefix="/api/documents", tags=["documents"])


def get_document_settings() -> Settings:
    return get_settings()


def get_document_store(settings: Settings = Depends(get_document_settings)) -> DocumentStore:
    return DocumentStore(settings.documents_metadata_file)


def get_document_chroma_service(
    settings: Settings = Depends(get_document_settings),
) -> ChromaService:
    return get_chroma_service(settings)


@router.post("/upload", response_model=DocumentResponse)
async def upload_document(
    file: UploadFile = File(...),
    settings: Settings = Depends(get_document_settings),
    store: DocumentStore = Depends(get_document_store),
) -> DocumentMetadata:
    document_id = str(uuid4())
    saved = await save_upload_file(file, document_id=document_id, settings=settings)
    now = datetime.now(timezone.utc).isoformat()
    metadata = DocumentMetadata(
        document_id=document_id,
        original_filename=file.filename or "",
        stored_filename=saved.stored_filename,
        file_ext=saved.file_ext,
        mime_type=saved.mime_type,
        file_size=saved.file_size,
        status="uploaded",
        created_at=now,
        updated_at=now,
    )
    return store.add_document(metadata)


@router.get("", response_model=DocumentListResponse)
def list_documents(store: DocumentStore = Depends(get_document_store)) -> DocumentListResponse:
    documents = sorted(store.list_documents(), key=lambda doc: doc.created_at, reverse=True)
    return DocumentListResponse(documents=documents, total=len(documents))


@router.get("/{document_id}", response_model=DocumentResponse)
def get_document(
    document_id: str,
    store: DocumentStore = Depends(get_document_store),
) -> DocumentMetadata:
    document = store.get_document(document_id)
    if document is None:
        raise AppError(
            message="Document not found.",
            status_code=404,
            error_code="DOCUMENT_NOT_FOUND",
        )
    return document


@router.delete("/{document_id}", response_model=DocumentDeleteResponse)
def delete_document(
    document_id: str,
    settings: Settings = Depends(get_document_settings),
    store: DocumentStore = Depends(get_document_store),
    chroma_service: ChromaService = Depends(get_document_chroma_service),
) -> DocumentDeleteResponse:
    document = store.get_document(document_id)
    if document is None:
        raise AppError(
            message="Document not found.",
            status_code=404,
            error_code="DOCUMENT_NOT_FOUND",
        )

    target_path = settings.upload_path / document.stored_filename
    safe_path = ensure_safe_path(settings.upload_path, target_path)
    if document.status == "indexed" or document.vector_collection:
        validate_document_id(document_id)
        chroma_service.delete_document(document_id)

    safe_path.unlink(missing_ok=True)
    ParsedDocumentStore(settings.parsed_path).delete_parsed_document(document_id)
    ChunkStore(settings.chunks_path).delete_chunked_document(document_id)
    store.delete_document(document_id)
    return DocumentDeleteResponse(document_id=document_id, deleted=True)






