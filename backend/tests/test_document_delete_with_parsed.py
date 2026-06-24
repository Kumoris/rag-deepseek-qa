import pytest

from app.api.routes_documents import get_document_settings
from app.core.config import Settings
from app.main import app


@pytest.fixture
def temp_document_settings(tmp_path):
    settings = Settings(
        upload_dir=str(tmp_path / "uploads"),
        parsed_dir=str(tmp_path / "parsed"),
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
    ).json()


def test_delete_document_removes_parsed_json(client, temp_document_settings):
    uploaded = upload(client)
    document_id = uploaded["document_id"]
    assert client.post(f"/api/documents/{document_id}/parse").status_code == 200
    parsed_path = temp_document_settings.parsed_path / f"{document_id}.json"
    upload_path = temp_document_settings.upload_path / uploaded["stored_filename"]
    assert parsed_path.exists()
    assert upload_path.exists()

    response = client.delete(f"/api/documents/{document_id}")

    assert response.status_code == 200
    assert not parsed_path.exists()
    assert not upload_path.exists()
    assert client.get(f"/api/documents/{document_id}").status_code == 404


def test_delete_document_succeeds_when_parsed_json_missing(client, temp_document_settings):
    uploaded = upload(client)
    document_id = uploaded["document_id"]

    response = client.delete(f"/api/documents/{document_id}")

    assert response.status_code == 200
    assert response.json()["deleted"] is True
