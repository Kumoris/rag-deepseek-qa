from datetime import datetime, timezone

import pytest

from app.core.config import Settings
from app.core.exceptions import AppError
from app.schemas.document import DocumentMetadata
from app.services import document_parser
from app.services.document_parser import parse_document_file


DOC_ID = "550e8400-e29b-41d4-a716-446655440000"


class FakePage:
    def __init__(self, text=None, error=None):
        self.text = text
        self.error = error

    def extract_text(self):
        if self.error:
            raise self.error
        return self.text


class FakeReader:
    def __init__(self, path):
        self.pages = [FakePage("one"), FakePage(None), FakePage("three")]


class EmptyReader:
    def __init__(self, path):
        self.pages = [FakePage(""), FakePage(None)]


class BlankReader:
    def __init__(self, path):
        self.pages = [FakePage(" \n"), FakePage("\t")]


class RaisingReader:
    def __init__(self, path):
        raise RuntimeError("encrypted")


class PagesRaisingReader:
    @property
    def pages(self):
        raise RuntimeError("bad pages")

    def __init__(self, path):
        pass


class ExtractRaisingReader:
    def __init__(self, path):
        self.pages = [FakePage(error=RuntimeError("bad extract"))]


def parse_pdf(tmp_path, monkeypatch, reader_class):
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir()
    (upload_dir / "doc.pdf").write_bytes(b"%PDF fake")
    settings = Settings(upload_dir=str(upload_dir))
    now = datetime.now(timezone.utc).isoformat()
    metadata = DocumentMetadata(
        document_id=DOC_ID,
        original_filename="doc.pdf",
        stored_filename="doc.pdf",
        file_ext=".pdf",
        mime_type="application/pdf",
        file_size=1,
        status="uploaded",
        created_at=now,
        updated_at=now,
    )
    monkeypatch.setattr(document_parser, "_pdf_reader_class", lambda: reader_class)
    return parse_document_file(document_metadata=metadata, settings=settings)


def test_pdf_parses_pages(tmp_path, monkeypatch):
    parsed = parse_pdf(tmp_path, monkeypatch, FakeReader)

    assert parsed.parser == "pypdf"
    assert parsed.page_count == 3
    assert [page.page_number for page in parsed.pages] == [1, 2, 3]
    assert [page.text for page in parsed.pages] == ["one", "", "three"]
    assert parsed.total_chars == len("one") + len("three")


@pytest.mark.parametrize("reader", [EmptyReader, BlankReader])
def test_pdf_empty_text_is_rejected(tmp_path, monkeypatch, reader):
    with pytest.raises(AppError) as exc_info:
        parse_pdf(tmp_path, monkeypatch, reader)

    assert exc_info.value.error_code == "PARSED_TEXT_EMPTY"


@pytest.mark.parametrize("reader", [RaisingReader, PagesRaisingReader, ExtractRaisingReader])
def test_pdf_errors_are_wrapped(tmp_path, monkeypatch, reader):
    with pytest.raises(AppError) as exc_info:
        parse_pdf(tmp_path, monkeypatch, reader)

    assert exc_info.value.error_code == "PDF_PARSE_ERROR"
