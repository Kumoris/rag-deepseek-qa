from __future__ import annotations

from pydantic import BaseModel


class ChunkMetadata(BaseModel):
    original_filename: str
    stored_filename: str
    file_ext: str
    page_number: int


class DocumentChunk(BaseModel):
    chunk_id: str
    document_id: str
    chunk_index: int
    page_number: int
    text: str
    char_count: int
    start_char: int
    end_char: int
    metadata: ChunkMetadata


class ChunkedDocument(BaseModel):
    document_id: str
    original_filename: str
    stored_filename: str
    file_ext: str
    source_status: str
    status: str
    chunk_size: int
    chunk_overlap: int
    chunk_count: int
    chunks: list[DocumentChunk]
    created_at: str
    updated_at: str


class ChunkDocumentResponse(BaseModel):
    document_id: str
    status: str
    chunk_count: int
    chunk_file: str
    chunk_size: int
    chunk_overlap: int
