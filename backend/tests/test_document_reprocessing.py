from __future__ import annotations

import pytest

from app.api.routes_documents import get_document_settings
from app.api.routes_indexing import get_vector_index_service
from app.core.config import Settings
from app.main import app
from app.schemas.parsed_document import ParsedPage
from app.services.chunk_store import ChunkStore
from app.services.document_store import DocumentStore
from app.services.parsed_store import ParsedDocumentStore


class FakeIndexService:
    def __init__(self):
        self.invalidations = []

    def invalidate_document_index(self, document_id, fallback_status):
        self.invalidations.append((document_id, fallback_status))


@pytest.fixture
def reprocessing(tmp_path):
    settings = Settings(
        upload_dir=str(tmp_path / "uploads"),
        parsed_dir=str(tmp_path / "parsed"),
        chunks_dir=str(tmp_path / "chunks"),
        chroma_persist_dir=str(tmp_path / "chroma"),
        documents_metadata_path=str(tmp_path / "documents" / "metadata.json"),
        chunk_size=5,
        chunk_overlap=1,
    )
    index_service = FakeIndexService()
    app.dependency_overrides[get_document_settings] = lambda: settings
    app.dependency_overrides[get_vector_index_service] = lambda: index_service
    try:
        yield settings, index_service
    finally:
        app.dependency_overrides.pop(get_document_settings, None)
        app.dependency_overrides.pop(get_vector_index_service, None)


def upload_parse_chunk(client, content=b"old content") -> dict:
    uploaded = client.post(
        "/api/documents/upload",
        files={"file": ("notes.txt", content, "text/plain")},
    ).json()
    document_id = uploaded["document_id"]
    assert client.post(f"/api/documents/{document_id}/parse").status_code == 200
    assert client.post(f"/api/documents/{document_id}/chunk").status_code == 200
    return uploaded


def mark_indexed(settings: Settings, document_id: str) -> None:
    DocumentStore(settings.documents_metadata_file).update_document(
        document_id,
        {
            "status": "indexed",
            "indexed_at": "2026-01-01T00:00:00+00:00",
            "indexed_chunk_count": 3,
            "embedding_model": "BAAI/bge-m3",
            "embedding_dimension": 1024,
            "vector_collection": "rag_chunks_v2",
            "index_error": None,
        },
    )


def test_successful_reparse_invalidates_chunks_and_index(client, reprocessing):
    settings, index_service = reprocessing
    uploaded = upload_parse_chunk(client)
    document_id = uploaded["document_id"]
    mark_indexed(settings, document_id)
    (settings.upload_path / uploaded["stored_filename"]).write_text(
        "new source", encoding="utf-8"
    )

    response = client.post(f"/api/documents/{document_id}/parse")
    detail = client.get(f"/api/documents/{document_id}").json()

    assert response.status_code == 200
    assert index_service.invalidations == [(document_id, "uploaded")]
    assert ChunkStore(settings.chunks_path).load_chunked_document(document_id) is None
    assert ParsedDocumentStore(settings.parsed_path).load_parsed_document(
        document_id
    ).pages[0].text == "new source"
    assert detail["status"] == "parsed"
    assert detail["chunk_file"] is None
    assert detail["vector_collection"] is None
    assert detail["indexed_chunk_count"] is None


def test_failed_reparse_preserves_previous_parsed_chunks_and_index(client, reprocessing):
    settings, index_service = reprocessing
    uploaded = upload_parse_chunk(client)
    document_id = uploaded["document_id"]
    mark_indexed(settings, document_id)
    old_parsed = ParsedDocumentStore(settings.parsed_path).load_parsed_document(document_id)
    old_chunks = ChunkStore(settings.chunks_path).load_chunked_document(document_id)
    (settings.upload_path / uploaded["stored_filename"]).write_text(" \n", encoding="utf-8")

    response = client.post(f"/api/documents/{document_id}/parse")
    detail = client.get(f"/api/documents/{document_id}").json()

    assert response.status_code == 422
    assert index_service.invalidations == []
    assert ParsedDocumentStore(settings.parsed_path).load_parsed_document(document_id) == old_parsed
    assert ChunkStore(settings.chunks_path).load_chunked_document(document_id) == old_chunks
    assert detail["status"] == "indexed"
    assert detail["vector_collection"] == "rag_chunks_v2"
    assert detail["parse_error"] == "PARSED_TEXT_EMPTY"


def test_successful_rechunk_invalidates_index_but_failed_rechunk_preserves_it(
    client, reprocessing
):
    settings, index_service = reprocessing
    uploaded = upload_parse_chunk(client)
    document_id = uploaded["document_id"]
    parsed_store = ParsedDocumentStore(settings.parsed_path)
    chunk_store = ChunkStore(settings.chunks_path)

    mark_indexed(settings, document_id)
    parsed = parsed_store.load_parsed_document(document_id)
    parsed_store.save_parsed_document(
        parsed.model_copy(
            update={
                "pages": [ParsedPage(page_number=1, text="", char_count=0)],
                "total_chars": 0,
            }
        )
    )
    old_chunks = chunk_store.load_chunked_document(document_id)

    failed = client.post(f"/api/documents/{document_id}/chunk")
    failed_detail = client.get(f"/api/documents/{document_id}").json()
    assert failed.status_code == 422
    assert index_service.invalidations == []
    assert chunk_store.load_chunked_document(document_id) == old_chunks
    assert failed_detail["status"] == "indexed"
    assert failed_detail["vector_collection"] == "rag_chunks_v2"

    parsed_store.save_parsed_document(
        parsed.model_copy(
            update={
                "pages": [ParsedPage(page_number=1, text="new chunks", char_count=10)],
                "total_chars": 10,
            }
        )
    )
    succeeded = client.post(f"/api/documents/{document_id}/chunk")
    detail = client.get(f"/api/documents/{document_id}").json()

    assert succeeded.status_code == 200
    assert index_service.invalidations == [(document_id, "parsed")]
    assert chunk_store.load_chunked_document(document_id).chunks[0].text == "new c"
    assert detail["status"] == "chunked"
    assert detail["vector_collection"] is None
    assert detail["index_error"] is None
