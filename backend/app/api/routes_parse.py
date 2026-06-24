from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter, Depends

from app.api.routes_documents import get_document_settings, get_document_store
from app.core.config import Settings
from app.core.exceptions import AppError
from app.schemas.parsed_document import ParseDocumentResponse, ParsedDocument
from app.services.document_parser import parse_document_file
from app.services.document_store import DocumentStore
from app.services.parsed_store import ParsedDocumentStore
from app.utils.id_utils import validate_document_id


router = APIRouter(prefix="/api/documents", tags=["documents"])


def get_parsed_store(settings: Settings = Depends(get_document_settings)) -> ParsedDocumentStore:
    return ParsedDocumentStore(settings.parsed_path)


@router.post("/{document_id}/parse", response_model=ParseDocumentResponse)
def parse_document(
    document_id: str,
    settings: Settings = Depends(get_document_settings),
    document_store: DocumentStore = Depends(get_document_store),
    parsed_store: ParsedDocumentStore = Depends(get_parsed_store),
) -> ParseDocumentResponse:
    validate_document_id(document_id)
    document = document_store.get_document(document_id)
    if document is None:
        raise AppError(
            message="Document not found.",
            status_code=404,
            error_code="DOCUMENT_NOT_FOUND",
        )

    try:
        parsed = parse_document_file(document_metadata=document, settings=settings)
        parsed_store.save_parsed_document(parsed)
        parsed_file = f"{document_id}.json"
        parsed_at = datetime.now(timezone.utc).isoformat()
        document_store.update_document(
            document_id,
            {
                "status": "parsed",
                "parsed_file": parsed_file,
                "parsed_at": parsed_at,
                "page_count": parsed.page_count,
                "total_chars": parsed.total_chars,
                "parse_error": None,
            },
        )
    except AppError as exc:
        document_store.update_document(
            document_id,
            {"status": "failed", "parse_error": exc.error_code},
        )
        raise

    return ParseDocumentResponse(
        document_id=document_id,
        status="parsed",
        page_count=parsed.page_count,
        total_chars=parsed.total_chars,
        parsed_file=parsed_file,
    )


@router.get("/{document_id}/parsed", response_model=ParsedDocument)
def get_parsed_document(
    document_id: str,
    parsed_store: ParsedDocumentStore = Depends(get_parsed_store),
) -> ParsedDocument:
    parsed = parsed_store.load_parsed_document(document_id)
    if parsed is None:
        raise AppError(
            message="Parsed document not found.",
            status_code=404,
            error_code="PARSED_DOCUMENT_NOT_FOUND",
        )
    return parsed
