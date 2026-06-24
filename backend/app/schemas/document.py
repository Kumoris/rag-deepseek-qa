from __future__ import annotations

from pydantic import BaseModel


class DocumentResponse(BaseModel):
    document_id: str
    original_filename: str
    stored_filename: str
    file_ext: str
    mime_type: str | None = None
    file_size: int
    status: str
    created_at: str
    updated_at: str
    parsed_file: str | None = None
    parsed_at: str | None = None
    page_count: int | None = None
    total_chars: int | None = None
    parse_error: str | None = None
    chunk_file: str | None = None
    chunked_at: str | None = None
    chunk_count: int | None = None
    chunk_size: int | None = None
    chunk_overlap: int | None = None
    chunk_error: str | None = None
    indexed_at: str | None = None
    indexed_chunk_count: int | None = None
    embedding_model: str | None = None
    embedding_dimension: int | None = None
    vector_collection: str | None = None
    index_error: str | None = None


class DocumentMetadata(DocumentResponse):
    status: str = "uploaded"


class DocumentListResponse(BaseModel):
    documents: list[DocumentResponse]
    total: int


class DocumentDeleteResponse(BaseModel):
    document_id: str
    deleted: bool
