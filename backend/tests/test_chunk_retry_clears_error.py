from datetime import datetime, timezone

import pytest

from app.api.routes_documents import get_document_settings
from app.core.config import Settings
from app.main import app
from app.schemas.parsed_document import ParsedDocument, ParsedPage
from app.services.parsed_store import ParsedDocumentStore


@pytest.fixture
def temp_document_settings(tmp_path):
    settings = Settings(
        upload_dir=str(tmp_path / "uploads"),
        parsed_dir=str(tmp_path / "parsed"),
        chunks_dir=str(tmp_path / "chunks"),
        documents_metadata_path=str(tmp_path / "documents" / "metadata.json"),
        chunk_size=5,
        chunk_overlap=1,
    )
    app.dependency_overrides[get_document_settings] = lambda: settings
    try:
        yield settings
    finally:
        app.dependency_overrides.pop(get_document_settings, None)


def test_chunk_retry_clears_old_chunk_error(client, temp_document_settings):
    uploaded = client.post(
        "/api/documents/upload",
        files={"file": ("notes.txt", b"hello", "text/plain")},
    ).json()
    document_id = uploaded["document_id"]
    now = datetime.now(timezone.utc).isoformat()
    ParsedDocumentStore(temp_document_settings.parsed_path).save_parsed_document(
        ParsedDocument(
            document_id=document_id,
            original_filename="notes.txt",
            stored_filename=uploaded["stored_filename"],
            file_ext=".txt",
            status="parsed",
            parser="plain_text",
            page_count=1,
            total_chars=4,
            pages=[ParsedPage(page_number=1, text="   ", char_count=3)],
            created_at=now,
            updated_at=now,
        )
    )
    assert client.post(f"/api/documents/{document_id}/chunk").status_code == 422
    assert client.get(f"/api/documents/{document_id}").json()["chunk_error"] == "CHUNKS_EMPTY"

    ParsedDocumentStore(temp_document_settings.parsed_path).save_parsed_document(
        ParsedDocument(
            document_id=document_id,
            original_filename="notes.txt",
            stored_filename=uploaded["stored_filename"],
            file_ext=".txt",
            status="parsed",
            parser="plain_text",
            page_count=1,
            total_chars=5,
            pages=[ParsedPage(page_number=1, text="fixed", char_count=5)],
            created_at=now,
            updated_at=now,
        )
    )
    response = client.post(f"/api/documents/{document_id}/chunk")
    detail = client.get(f"/api/documents/{document_id}").json()

    assert response.status_code == 200
    assert detail["status"] == "chunked"
    assert detail["chunk_error"] is None
