import pytest

from app.api.routes_documents import get_document_settings
from app.core.config import Settings
from app.main import app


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


def upload_parse_chunk(client):
    uploaded = client.post(
        "/api/documents/upload",
        files={"file": ("notes.txt", b"hello world", "text/plain")},
    ).json()
    document_id = uploaded["document_id"]
    assert client.post(f"/api/documents/{document_id}/parse").status_code == 200
    assert client.post(f"/api/documents/{document_id}/chunk").status_code == 200
    return uploaded


def test_delete_document_removes_chunks_json(client, temp_document_settings):
    uploaded = upload_parse_chunk(client)
    document_id = uploaded["document_id"]
    upload_path = temp_document_settings.upload_path / uploaded["stored_filename"]
    parsed_path = temp_document_settings.parsed_path / f"{document_id}.json"
    chunk_path = temp_document_settings.chunks_path / f"{document_id}.json"
    assert upload_path.exists()
    assert parsed_path.exists()
    assert chunk_path.exists()

    response = client.delete(f"/api/documents/{document_id}")

    assert response.status_code == 200
    assert not upload_path.exists()
    assert not parsed_path.exists()
    assert not chunk_path.exists()
    assert client.get(f"/api/documents/{document_id}").status_code == 404


def test_delete_document_succeeds_when_chunks_json_missing(client, temp_document_settings):
    uploaded = upload_parse_chunk(client)
    document_id = uploaded["document_id"]
    (temp_document_settings.chunks_path / f"{document_id}.json").unlink()

    response = client.delete(f"/api/documents/{document_id}")

    assert response.status_code == 200
    assert response.json()["deleted"] is True
