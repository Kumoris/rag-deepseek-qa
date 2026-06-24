import json
from pathlib import Path

import pytest

from app.api.routes_documents import get_document_settings
from app.core.config import Settings
from app.main import app
from app.schemas.document import DocumentMetadata
from app.services.document_store import DocumentStore


@pytest.fixture
def temp_document_settings(tmp_path):
    settings = Settings(
        upload_dir=str(tmp_path / "uploads"),
        documents_metadata_path=str(tmp_path / "documents" / "metadata.json"),
    )
    app.dependency_overrides[get_document_settings] = lambda: settings
    try:
        yield settings
    finally:
        app.dependency_overrides.pop(get_document_settings, None)


def upload(client, filename="notes.txt", content=b"hello"):
    return client.post(
        "/api/documents/upload",
        files={"file": (filename, content, "text/plain")},
    )


def assert_no_paths(payload, settings):
    text = str(payload)
    assert str(settings.upload_path) not in text
    assert str(settings.documents_metadata_file) not in text
    assert "saved_path" not in text


def test_list_and_detail_after_upload(client, temp_document_settings):
    uploaded = upload(client).json()
    document_id = uploaded["document_id"]

    list_response = client.get("/api/documents")
    detail_response = client.get(f"/api/documents/{document_id}")

    assert list_response.status_code == 200
    assert list_response.json()["total"] == 1
    assert list_response.json()["documents"][0]["document_id"] == document_id
    assert detail_response.status_code == 200
    assert detail_response.json()["document_id"] == document_id
    assert_no_paths(list_response.json(), temp_document_settings)
    assert_no_paths(detail_response.json(), temp_document_settings)


def test_missing_document_returns_404(client, temp_document_settings):
    response = client.get("/api/documents/missing")

    assert response.status_code == 404
    assert response.json()["error_code"] == "DOCUMENT_NOT_FOUND"


def test_delete_document_removes_file_and_metadata(client, temp_document_settings):
    uploaded = upload(client).json()
    document_id = uploaded["document_id"]
    stored_path = temp_document_settings.upload_path / uploaded["stored_filename"]

    response = client.delete(f"/api/documents/{document_id}")

    assert response.status_code == 200
    assert response.json() == {"document_id": document_id, "deleted": True}
    assert not stored_path.exists()
    assert client.get(f"/api/documents/{document_id}").status_code == 404
    assert json.loads(temp_document_settings.documents_metadata_file.read_text(encoding="utf-8")) == []


def test_delete_allows_missing_file_when_metadata_exists(client, temp_document_settings):
    uploaded = upload(client).json()
    document_id = uploaded["document_id"]
    (temp_document_settings.upload_path / uploaded["stored_filename"]).unlink()

    response = client.delete(f"/api/documents/{document_id}")

    assert response.status_code == 200
    assert response.json()["deleted"] is True


def test_repeated_delete_returns_404(client, temp_document_settings):
    uploaded = upload(client).json()
    document_id = uploaded["document_id"]

    assert client.delete(f"/api/documents/{document_id}").status_code == 200
    assert client.delete(f"/api/documents/{document_id}").status_code == 404


def test_delete_uses_safe_path(client, temp_document_settings):
    now = "2026-01-01T00:00:00+00:00"
    store = DocumentStore(temp_document_settings.documents_metadata_file)
    store.add_document(
        DocumentMetadata(
            document_id="bad-doc",
            original_filename="bad.txt",
            stored_filename="../bad.txt",
            file_ext=".txt",
            mime_type="text/plain",
            file_size=1,
            status="uploaded",
            created_at=now,
            updated_at=now,
        )
    )

    response = client.delete("/api/documents/bad-doc")

    assert response.status_code == 400
    assert response.json()["error_code"] == "INVALID_FILE_PATH"
