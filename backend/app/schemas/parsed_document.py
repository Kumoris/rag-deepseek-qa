from __future__ import annotations

from pydantic import BaseModel


class ParsedPage(BaseModel):
    page_number: int
    text: str
    char_count: int


class ParsedDocument(BaseModel):
    document_id: str
    original_filename: str
    stored_filename: str
    file_ext: str
    status: str
    parser: str
    page_count: int
    total_chars: int
    pages: list[ParsedPage]
    created_at: str
    updated_at: str


class ParseDocumentResponse(BaseModel):
    document_id: str
    status: str
    page_count: int
    total_chars: int
    parsed_file: str
