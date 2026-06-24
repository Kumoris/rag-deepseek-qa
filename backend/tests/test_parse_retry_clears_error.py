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


def upload(client, content):
    return client.post(
        "/api/documents/upload",
        files={"file": ("notes.txt", content, "text/plain")},
    ).json()


def test_parse_retry_clears_old_parse_error(client, temp_document_settings):
    uploaded = upload(client, b"  \n")
    document_id = uploaded["document_id"]

    failed = client.post(f"/api/documents/{document_id}/parse")
    assert failed.status_code == 422
    assert client.get(f"/api/documents/{document_id}").json()["parse_error"] == "PARSED_TEXT_EMPTY"

    (temp_document_settings.upload_path / uploaded["stored_filename"]).write_text("fixed", encoding="utf-8")
    retried = client.post(f"/api/documents/{document_id}/parse")
    detail = client.get(f"/api/documents/{document_id}").json()

    assert retried.status_code == 200
    assert detail["status"] == "parsed"
    assert detail["parse_error"] is None
