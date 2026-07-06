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
    )


def test_parse_txt_document_and_get_parsed(client, temp_document_settings):
    uploaded = upload(client, content=b"hello world").json()
    document_id = uploaded["document_id"]

    parse_response = client.post(f"/api/documents/{document_id}/parse")
    parsed_response = client.get(f"/api/documents/{document_id}/parsed")
    detail_response = client.get(f"/api/documents/{document_id}")

    assert parse_response.status_code == 200
    assert parse_response.json()["status"] == "parsed"
    assert parse_response.json()["page_count"] == 1
    assert parse_response.json()["total_chars"] == len("hello world")
    assert parse_response.json()["parsed_file"] == f"{document_id}.json"
    assert (temp_document_settings.parsed_path / f"{document_id}.json").is_file()
    assert detail_response.json()["status"] == "parsed"
    assert detail_response.json()["parse_error"] is None
    assert parsed_response.status_code == 200
    assert parsed_response.json()["pages"][0]["text"] == "hello world"
    assert str(temp_document_settings.parsed_path) not in str(parse_response.json())
    assert str(temp_document_settings.upload_path) not in str(parsed_response.json())


def test_parse_rejects_invalid_document_id(client, temp_document_settings):
    response = client.post("/api/documents/abc.def/parse")

    assert response.status_code == 400


def test_parse_missing_document_returns_404(client, temp_document_settings):
    response = client.post("/api/documents/550e8400-e29b-41d4-a716-446655440000/parse")

    assert response.status_code == 404
    assert response.json()["error_code"] == "DOCUMENT_NOT_FOUND"


def test_parse_missing_upload_file_marks_failed(client, temp_document_settings):
    uploaded = upload(client).json()
    document_id = uploaded["document_id"]
    (temp_document_settings.upload_path / uploaded["stored_filename"]).unlink()

    response = client.post(f"/api/documents/{document_id}/parse")
    detail = client.get(f"/api/documents/{document_id}").json()

    assert response.status_code == 404
    assert response.json()["error_code"] == "DOCUMENT_FILE_NOT_FOUND"
    assert detail["status"] == "failed"
    assert detail["parse_error"] == "DOCUMENT_FILE_NOT_FOUND"


def test_parse_empty_text_marks_failed(client, temp_document_settings):
    uploaded = upload(client, content=b"  \n").json()
    document_id = uploaded["document_id"]

    response = client.post(f"/api/documents/{document_id}/parse")
    detail = client.get(f"/api/documents/{document_id}").json()

    assert response.status_code == 422
    assert response.json()["error_code"] == "PARSED_TEXT_EMPTY"
    assert detail["status"] == "failed"
    assert detail["parse_error"] == "PARSED_TEXT_EMPTY"


def test_get_missing_parsed_returns_404(client, temp_document_settings):
    response = client.get("/api/documents/550e8400-e29b-41d4-a716-446655440000/parsed")

    assert response.status_code == 404
    assert response.json()["error_code"] == "PARSED_DOCUMENT_NOT_FOUND"



def test_parse_bad_pdf_returns_pdf_parse_error(client, temp_document_settings):
    response = client.post(
        "/api/documents/upload",
        files={"file": ("bad.pdf", b"not a pdf", "application/pdf")},
    )
    document_id = response.json()["document_id"]

    parse_response = client.post(f"/api/documents/{document_id}/parse")
    detail = client.get(f"/api/documents/{document_id}").json()

    assert parse_response.status_code == 400
    assert parse_response.json()["error_code"] == "PDF_PARSE_ERROR"
    assert detail["status"] == "failed"
    assert detail["parse_error"] == "PDF_PARSE_ERROR"


def test_visual_parse_error_does_not_leak_paths(client, temp_document_settings):
    temp_document_settings.pdf_parse_backend = "visual"
    response = client.post(
        "/api/documents/upload",
        files={"file": ("doc.pdf", b"%PDF fake", "application/pdf")},
    )
    document_id = response.json()["document_id"]

    parse_response = client.post(f"/api/documents/{document_id}/parse")
    body = parse_response.json()

    assert parse_response.status_code == 400
    assert body["error_code"] == "VISUAL_PARSER_NOT_CONFIGURED"
    assert "PDF-Extract-Kit" not in str(body)
    assert str(temp_document_settings.upload_path) not in str(body)

