from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone

from app.core.exceptions import AppError
from app.schemas.chunk import ChunkedDocument, ChunkMetadata, DocumentChunk
from app.schemas.parsed_document import ParsedDocument

MARKDOWN_PARSERS = {"visual_pdf_extract_kit", "pypdf_visual_pdf_extract_kit"}


@dataclass
class TextChunkSpan:
    text: str
    start_char: int
    end_char: int


def _validate_chunk_config(chunk_size: int, chunk_overlap: int) -> None:
    if chunk_size <= 0 or chunk_overlap < 0 or chunk_size <= chunk_overlap:
        raise AppError(
            message="Invalid chunk configuration.",
            status_code=400,
            error_code="INVALID_CHUNK_CONFIG",
        )


def split_text_into_chunks(
    text: str,
    *,
    chunk_size: int,
    chunk_overlap: int,
) -> list[TextChunkSpan]:
    _validate_chunk_config(chunk_size, chunk_overlap)
    chunks: list[TextChunkSpan] = []
    start = 0
    n = len(text)

    while start < n:
        end = min(start + chunk_size, n)
        chunk_text = text[start:end]
        if chunk_text.strip():
            chunks.append(TextChunkSpan(text=chunk_text, start_char=start, end_char=end))
        if end >= n:
            break
        next_start = end - chunk_overlap
        start = next_start if next_start > start else start + 1

    return chunks


def split_markdown_into_chunks(
    text: str,
    *,
    chunk_size: int,
    chunk_overlap: int,
) -> list[TextChunkSpan]:
    _validate_chunk_config(chunk_size, chunk_overlap)
    blocks = _markdown_blocks(text)
    if not blocks:
        return []

    chunks: list[TextChunkSpan] = []
    group_start: int | None = None
    group_end: int | None = None

    def flush_group() -> None:
        nonlocal group_start, group_end
        if group_start is not None and group_end is not None:
            chunk_text = text[group_start:group_end].strip()
            if chunk_text.strip():
                chunks.append(
                    TextChunkSpan(
                        text=chunk_text,
                        start_char=group_start,
                        end_char=group_end,
                    )
                )
        group_start = None
        group_end = None

    for block in blocks:
        if len(block.text) > chunk_size:
            flush_group()
            chunks.extend(
                TextChunkSpan(
                    text=span.text,
                    start_char=block.start_char + span.start_char,
                    end_char=block.start_char + span.end_char,
                )
                for span in split_text_into_chunks(
                    block.text,
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                )
            )
            continue

        if group_start is None:
            group_start, group_end = block.start_char, block.end_char
        elif len(text[group_start:block.end_char]) <= chunk_size:
            group_end = block.end_char
        else:
            flush_group()
            group_start, group_end = block.start_char, block.end_char

    flush_group()
    return chunks


def _markdown_blocks(text: str) -> list[TextChunkSpan]:
    blocks: list[TextChunkSpan] = []
    block_start: int | None = None
    pos = 0

    for line in text.splitlines(keepends=True):
        if line.strip():
            if block_start is None:
                block_start = pos
        elif block_start is not None:
            blocks.append(
                TextChunkSpan(
                    text=text[block_start:pos],
                    start_char=block_start,
                    end_char=pos,
                )
            )
            block_start = None
        pos += len(line)

    if block_start is not None:
        blocks.append(
            TextChunkSpan(
                text=text[block_start:pos],
                start_char=block_start,
                end_char=pos,
            )
        )

    return [block for block in blocks if block.text.strip()]


def chunk_parsed_document(
    *,
    parsed_document: ParsedDocument,
    chunk_size: int,
    chunk_overlap: int,
) -> ChunkedDocument:
    _validate_chunk_config(chunk_size, chunk_overlap)
    chunks: list[DocumentChunk] = []

    for page in parsed_document.pages:
        if not page.text.strip():
            continue
        splitter = (
            split_markdown_into_chunks
            if parsed_document.parser in MARKDOWN_PARSERS
            else split_text_into_chunks
        )
        for span in splitter(
            page.text,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        ):
            chunk_index = len(chunks)
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{parsed_document.document_id}_{chunk_index:06d}",
                    document_id=parsed_document.document_id,
                    chunk_index=chunk_index,
                    page_number=page.page_number,
                    text=span.text,
                    char_count=len(span.text),
                    start_char=span.start_char,
                    end_char=span.end_char,
                    metadata=ChunkMetadata(
                        original_filename=parsed_document.original_filename,
                        stored_filename=parsed_document.stored_filename,
                        file_ext=parsed_document.file_ext,
                        page_number=page.page_number,
                    ),
                )
            )

    if not chunks:
        raise AppError(
            message="No chunks generated.",
            status_code=422,
            error_code="CHUNKS_EMPTY",
        )

    now = datetime.now(timezone.utc).isoformat()
    return ChunkedDocument(
        document_id=parsed_document.document_id,
        original_filename=parsed_document.original_filename,
        stored_filename=parsed_document.stored_filename,
        file_ext=parsed_document.file_ext,
        source_status=parsed_document.status,
        status="chunked",
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        chunk_count=len(chunks),
        chunks=chunks,
        created_at=now,
        updated_at=now,
    )
