from __future__ import annotations

from pydantic import BaseModel


class IndexDocumentResponse(BaseModel):
    document_id: str
    status: str
    collection: str
    embedding_model: str
    embedding_dimension: int
    indexed_chunk_count: int
    indexed_at: str


class DeleteDocumentIndexResponse(BaseModel):
    document_id: str
    deleted: bool
    collection: str
    deleted_vector_count: int | None = None


class IndexedDocumentItem(BaseModel):
    document_id: str
    original_filename: str
    file_ext: str
    status: str
    indexed_chunk_count: int | None = None
    embedding_model: str | None = None
    indexed_at: str | None = None


class IndexedDocumentsResponse(BaseModel):
    collection: str
    documents: list[IndexedDocumentItem]
    count: int
