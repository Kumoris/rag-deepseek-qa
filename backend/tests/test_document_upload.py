import json
from pathlib import Path

import pytest

from app.api.routes_documents import get_document_settings
from app.core.config import Settings
from app.main import app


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


def upload(client, filename, content=b"hello", content_type="text/plain"):
    return client.post(
        "/api/documents/upload",
        files={"file": (filename, content, content_type)},
    )


@pytest.mark.parametrize(
    ("filename", "content_type"),
    [
        ("notes.txt", "text/plain"),
        ("notes.md", "application/octet-stream"),
        ("notes.markdown", "text/markdown"),
        ("notes.pdf", "application/pdf"),
    ],
)
def test_upload_supported_files(client, temp_document_settings, filename, content_type):
    response = upload(client, filename, b"content", content_type)
    data = response.json()

    assert response.status_code == 200
    assert data["original_filename"] == filename
    assert data["mime_type"] == content_type
    assert data["status"] == "uploaded"
    assert "saved_path" not in data
    assert "api_key" not in data
    assert str(temp_document_settings.upload_path) not in str(data)
    assert (temp_document_settings.upload_path / data["stored_filename"]).is_file()

    metadata = json.loads(temp_document_settings.documents_metadata_file.read_text(encoding="utf-8"))
    assert metadata[0]["stored_filename"] == data["stored_filename"]
    assert "saved_path" not in metadata[0]
    assert str(temp_document_settings.upload_path) not in str(metadata[0])


@pytest.mark.parametrize("filename", ["malware.exe", "README"])
def test_upload_rejects_bad_extensions(client, temp_document_settings, filename):
    response = upload(client, filename)

    assert response.status_code == 400
    assert response.json()["error_code"] == "UNSUPPORTED_FILE_TYPE"


def test_upload_rejects_empty_file(client, temp_document_settings):
    response = upload(client, "empty.txt", b"")

    assert response.status_code == 400
    assert response.json()["error_code"] == "EMPTY_FILE"


def test_upload_rejects_oversized_file_and_removes_tmp(client, tmp_path):
    settings = Settings(
        upload_dir=str(tmp_path / "uploads"),
        documents_metadata_path=str(tmp_path / "documents" / "metadata.json"),
        max_upload_size_mb=1,
    )
    app.dependency_overrides[get_document_settings] = lambda: settings
    try:
        response = upload(client, "big.txt", b"x" * (1024 * 1024 + 1))
    finally:
        app.dependency_overrides.pop(get_document_settings, None)

    assert response.status_code == 413
    assert response.json()["error_code"] == "FILE_TOO_LARGE"
    assert list(settings.upload_path.glob("*")) == []


def test_upload_sanitizes_dangerous_filename(client, temp_document_settings):
    response = upload(client, "../../secret.txt", b"secret")
    data = response.json()

    assert response.status_code == 200
    assert "/" not in data["stored_filename"]
    assert "\\" not in data["stored_filename"]
    assert (temp_document_settings.upload_path / data["stored_filename"]).is_file()
    assert not (temp_document_settings.upload_path.parent / "secret.txt").exists()
