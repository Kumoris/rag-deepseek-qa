from datetime import datetime, timezone

import pytest

from app.api.routes_documents import get_document_settings
from app.core.config import Settings
from app.main import app
from app.schemas.parsed_document import ParsedDocument, ParsedPage
from app.services.parsed_store import ParsedDocumentStore


DOC_ID = "550e8400-e29b-41d4-a716-446655440000"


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


def upload(client, content=b"hello world"):
    return client.post(
        "/api/documents/upload",
        files={"file": ("notes.txt", content, "text/plain")},
    ).json()


def upload_parse(client, content=b"hello world"):
    uploaded = upload(client, content)
    assert client.post(f"/api/documents/{uploaded['document_id']}/parse").status_code == 200
    return uploaded


def save_parsed(settings, document_id, status="parsed", text="hello"):
    now = datetime.now(timezone.utc).isoformat()
    parsed = ParsedDocument(
        document_id=document_id,
        original_filename="notes.txt",
        stored_filename="stored_notes.txt",
        file_ext=".txt",
        status=status,
        parser="plain_text",
        page_count=1,
        total_chars=len(text),
        pages=[ParsedPage(page_number=1, text=text, char_count=len(text))],
        created_at=now,
        updated_at=now,
    )
    ParsedDocumentStore(settings.parsed_path).save_parsed_document(parsed)


def test_chunk_txt_document_and_get_chunks(client, temp_document_settings):
    uploaded = upload_parse(client, b"hello world")
    document_id = uploaded["document_id"]

    chunk_response = client.post(f"/api/documents/{document_id}/chunk")
    chunks_response = client.get(f"/api/documents/{document_id}/chunks")
    detail = client.get(f"/api/documents/{document_id}").json()

    assert chunk_response.status_code == 200
    assert chunk_response.json()["status"] == "chunked"
    assert chunk_response.json()["chunk_file"] == f"{document_id}.json"
    assert chunk_response.json()["chunk_size"] == 5
    assert chunk_response.json()["chunk_overlap"] == 1
    assert (temp_document_settings.chunks_path / f"{document_id}.json").is_file()
    assert detail["status"] == "chunked"
    assert detail["chunk_error"] is None
    assert chunks_response.status_code == 200
    assert chunks_response.json()["chunks"][0]["text"] == "hello"
    assert str(temp_document_settings.chunks_path) not in str(chunks_response.json())
    assert str(temp_document_settings.upload_path) not in str(chunks_response.json())


def test_chunk_rejects_invalid_document_id(client, temp_document_settings):
    response = client.post("/api/documents/abc.def/chunk")

    assert response.status_code == 400
    assert response.json()["error_code"] == "INVALID_DOCUMENT_ID"


def test_chunk_missing_document_returns_404(client, temp_document_settings):
    response = client.post(f"/api/documents/{DOC_ID}/chunk")

    assert response.status_code == 404
    assert response.json()["error_code"] == "DOCUMENT_NOT_FOUND"


def test_chunk_missing_parsed_json_marks_failed(client, temp_document_settings):
    uploaded = upload(client)
    document_id = uploaded["document_id"]

    response = client.post(f"/api/documents/{document_id}/chunk")
    detail = client.get(f"/api/documents/{document_id}").json()

    assert response.status_code == 404
    assert response.json()["error_code"] == "PARSED_DOCUMENT_NOT_FOUND"
    assert detail["status"] == "uploaded"
    assert detail["chunk_error"] == "PARSED_DOCUMENT_NOT_FOUND"


def test_chunk_requires_parsed_status(client, temp_document_settings):
    uploaded = upload(client)
    document_id = uploaded["document_id"]
    save_parsed(temp_document_settings, document_id, status="failed", text="hello")

    response = client.post(f"/api/documents/{document_id}/chunk")

    assert response.status_code == 409
    assert response.json()["error_code"] == "DOCUMENT_NOT_PARSED"


def test_chunk_empty_text_marks_failed(client, temp_document_settings):
    uploaded = upload(client)
    document_id = uploaded["document_id"]
    save_parsed(temp_document_settings, document_id, status="parsed", text="   \n")

    response = client.post(f"/api/documents/{document_id}/chunk")
    detail = client.get(f"/api/documents/{document_id}").json()

    assert response.status_code == 422
    assert response.json()["error_code"] == "CHUNKS_EMPTY"
    assert detail["status"] == "uploaded"
    assert detail["chunk_error"] == "CHUNKS_EMPTY"


def test_get_missing_chunks_returns_404(client, temp_document_settings):
    response = client.get(f"/api/documents/{DOC_ID}/chunks")

    assert response.status_code == 404
    assert response.json()["error_code"] == "CHUNKS_NOT_FOUND"
