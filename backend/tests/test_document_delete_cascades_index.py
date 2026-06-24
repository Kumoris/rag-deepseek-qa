from __future__ import annotations

import json
from datetime import datetime, timezone

import pytest

from app.api.routes_documents import get_document_chroma_service, get_document_settings
from app.core.config import Settings
from app.core.exceptions import AppError
from app.main import app
from app.schemas.chunk import ChunkedDocument, ChunkMetadata, DocumentChunk
from app.schemas.document import DocumentMetadata
from app.schemas.parsed_document import ParsedDocument, ParsedPage
from app.services.chunk_store import ChunkStore
from app.services.document_store import DocumentStore
from app.services.parsed_store import ParsedDocumentStore


DOC_ID = "550e8400-e29b-41d4-a716-446655440000"
OTHER_ID = "650e8400-e29b-41d4-a716-446655440000"


class FakeChromaService:
    def __init__(self, *, fail=False):
        self.fail = fail
        self.deleted = []
        self.vectors = {DOC_ID: ["a"], OTHER_ID: ["b"]}

    def delete_document(self, document_id):
        self.deleted.append(document_id)
        if self.fail:
            raise AppError("Chroma delete failed.", 503, "CHROMA_DELETE_FAILED")
        return len(self.vectors.pop(document_id, []))


@pytest.fixture
def temp_delete_app(tmp_path):
    settings = Settings(
        upload_dir=str(tmp_path / "uploads"),
        parsed_dir=str(tmp_path / "parsed"),
        chunks_dir=str(tmp_path / "chunks"),
        chroma_persist_dir=str(tmp_path / "chroma"),
        documents_metadata_path=str(tmp_path / "documents" / "metadata.json"),
    )
    chroma = FakeChromaService()
    app.dependency_overrides[get_document_settings] = lambda: settings
    app.dependency_overrides[get_document_chroma_service] = lambda: chroma
    try:
        yield settings, chroma
    finally:
        app.dependency_overrides.pop(get_document_settings, None)
        app.dependency_overrides.pop(get_document_chroma_service, None)


def now():
    return datetime.now(timezone.utc).isoformat()


def prepare_indexed_document(settings):
    timestamp = now()
    settings.upload_path.mkdir(parents=True, exist_ok=True)
    (settings.upload_path / "stored_notes.txt").write_text("hello", encoding="utf-8")
    DocumentStore(settings.documents_metadata_file).add_document(
        DocumentMetadata(
            document_id=DOC_ID,
            original_filename="notes.txt",
            stored_filename="stored_notes.txt",
            file_ext=".txt",
            mime_type="text/plain",
            file_size=5,
            status="indexed",
            created_at=timestamp,
            updated_at=timestamp,
            parsed_file=f"{DOC_ID}.json",
            chunk_file=f"{DOC_ID}.json",
            vector_collection="rag_chunks",
        )
    )
    ParsedDocumentStore(settings.parsed_path).save_parsed_document(
        ParsedDocument(
            document_id=DOC_ID,
            original_filename="notes.txt",
            stored_filename="stored_notes.txt",
            file_ext=".txt",
            status="parsed",
            parser="plain_text",
            page_count=1,
            total_chars=5,
            pages=[ParsedPage(page_number=1, text="hello", char_count=5)],
            created_at=timestamp,
            updated_at=timestamp,
        )
    )
    ChunkStore(settings.chunks_path).save_chunked_document(
        ChunkedDocument(
            document_id=DOC_ID,
            original_filename="notes.txt",
            stored_filename="stored_notes.txt",
            file_ext=".txt",
            source_status="parsed",
            status="chunked",
            chunk_size=800,
            chunk_overlap=120,
            chunk_count=1,
            chunks=[
                DocumentChunk(
                    chunk_id=f"{DOC_ID}_000000",
                    document_id=DOC_ID,
                    chunk_index=0,
                    page_number=1,
                    text="hello",
                    char_count=5,
                    start_char=0,
                    end_char=5,
                    metadata=ChunkMetadata(
                        original_filename="notes.txt",
                        stored_filename="stored_notes.txt",
                        file_ext=".txt",
                        page_number=1,
                    ),
                )
            ],
            created_at=timestamp,
            updated_at=timestamp,
        )
    )


def test_delete_document_cascades_chroma_vectors(client, temp_delete_app):
    settings, chroma = temp_delete_app
    prepare_indexed_document(settings)

    response = client.delete(f"/api/documents/{DOC_ID}")

    assert response.status_code == 200
    assert chroma.deleted == [DOC_ID]
    assert DOC_ID not in chroma.vectors
    assert OTHER_ID in chroma.vectors
    assert not (settings.upload_path / "stored_notes.txt").exists()
    assert not (settings.parsed_path / f"{DOC_ID}.json").exists()
    assert not (settings.chunks_path / f"{DOC_ID}.json").exists()
    assert DocumentStore(settings.documents_metadata_file).get_document(DOC_ID) is None


def test_delete_document_returns_safe_error_when_chroma_delete_fails(client, tmp_path):
    settings = Settings(
        upload_dir=str(tmp_path / "uploads"),
        parsed_dir=str(tmp_path / "parsed"),
        chunks_dir=str(tmp_path / "chunks"),
        chroma_persist_dir=str(tmp_path / "chroma"),
        documents_metadata_path=str(tmp_path / "documents" / "metadata.json"),
    )
    chroma = FakeChromaService(fail=True)
    app.dependency_overrides[get_document_settings] = lambda: settings
    app.dependency_overrides[get_document_chroma_service] = lambda: chroma
    try:
        prepare_indexed_document(settings)
        response = client.delete(f"/api/documents/{DOC_ID}")
    finally:
        app.dependency_overrides.pop(get_document_settings, None)
        app.dependency_overrides.pop(get_document_chroma_service, None)

    assert response.status_code == 503
    payload = json.dumps(response.json(), ensure_ascii=False)
    assert response.json()["error_code"] == "CHROMA_DELETE_FAILED"
    assert "traceback" not in payload.lower()
    assert str(settings.upload_path) not in payload

