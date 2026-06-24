from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from app.core.config import Settings
from app.core.exceptions import AppError
from app.schemas.document import DocumentMetadata
from app.schemas.parsed_document import ParsedDocument, ParsedPage
from app.utils.file_utils import ensure_safe_path


def _pdf_reader_class():
    from pypdf import PdfReader

    return PdfReader


def parse_text_file(file_path: Path) -> list[ParsedPage]:
    try:
        raw = file_path.read_bytes()
        try:
            text = raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = raw.decode("utf-8", errors="replace")
    except Exception as exc:
        raise AppError(
            message="Failed to parse text file.",
            status_code=400,
            error_code="TEXT_PARSE_ERROR",
        ) from exc

    return [ParsedPage(page_number=1, text=text, char_count=len(text))]


def parse_markdown_file(file_path: Path) -> list[ParsedPage]:
    return parse_text_file(file_path)


def parse_pdf_file(file_path: Path) -> list[ParsedPage]:
    try:
        from pypdf.errors import PdfReadError
    except Exception:
        PdfReadError = Exception

    try:
        reader = _pdf_reader_class()(str(file_path))
        pages = reader.pages
        parsed_pages = []
        for index, page in enumerate(pages, start=1):
            text = page.extract_text() or ""
            parsed_pages.append(
                ParsedPage(page_number=index, text=text, char_count=len(text))
            )
        return parsed_pages
    except PdfReadError as exc:
        raise AppError(
            message="Failed to parse PDF file.",
            status_code=400,
            error_code="PDF_PARSE_ERROR",
        ) from exc
    except Exception as exc:
        raise AppError(
            message="Failed to parse PDF file.",
            status_code=400,
            error_code="PDF_PARSE_ERROR",
        ) from exc


def _ensure_non_empty_text(pages: list[ParsedPage]) -> None:
    combined_text = "\n".join(page.text for page in pages)
    if not combined_text.strip():
        raise AppError(
            message="Parsed text is empty.",
            status_code=422,
            error_code="PARSED_TEXT_EMPTY",
        )


def parse_document_file(
    *,
    document_metadata: DocumentMetadata,
    settings: Settings,
) -> ParsedDocument:
    target_path = settings.upload_path / document_metadata.stored_filename
    safe_path = ensure_safe_path(settings.upload_path, target_path)
    if not safe_path.exists():
        raise AppError(
            message="Document file not found.",
            status_code=404,
            error_code="DOCUMENT_FILE_NOT_FOUND",
        )

    if document_metadata.file_ext == ".pdf":
        parser = "pypdf"
        pages = parse_pdf_file(safe_path)
    elif document_metadata.file_ext in {".txt", ".md", ".markdown"}:
        parser = "plain_text"
        pages = parse_markdown_file(safe_path)
    else:
        raise AppError(
            message="Unsupported file type.",
            status_code=400,
            error_code="UNSUPPORTED_FILE_TYPE",
        )

    _ensure_non_empty_text(pages)
    now = datetime.now(timezone.utc).isoformat()
    total_chars = sum(page.char_count for page in pages)

    return ParsedDocument(
        document_id=document_metadata.document_id,
        original_filename=document_metadata.original_filename,
        stored_filename=document_metadata.stored_filename,
        file_ext=document_metadata.file_ext,
        status="parsed",
        parser=parser,
        page_count=len(pages),
        total_chars=total_chars,
        pages=pages,
        created_at=now,
        updated_at=now,
    )

