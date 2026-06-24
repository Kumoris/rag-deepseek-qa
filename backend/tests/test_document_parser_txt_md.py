from datetime import datetime, timezone

import pytest

from app.core.config import Settings
from app.core.exceptions import AppError
from app.schemas.document import DocumentMetadata
from app.services.document_parser import parse_document_file


DOC_ID = "550e8400-e29b-41d4-a716-446655440000"


def make_metadata(filename, ext):
    now = datetime.now(timezone.utc).isoformat()
    return DocumentMetadata(
        document_id=DOC_ID,
        original_filename=filename,
        stored_filename=filename,
        file_ext=ext,
        mime_type="text/plain",
        file_size=1,
        status="uploaded",
        created_at=now,
        updated_at=now,
    )


def parse_tmp_file(tmp_path, filename, data):
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir()
    path = upload_dir / filename
    path.write_bytes(data)
    settings = Settings(upload_dir=str(upload_dir))
    return parse_document_file(document_metadata=make_metadata(filename, path.suffix), settings=settings)


def test_txt_file_parses(tmp_path):
    parsed = parse_tmp_file(tmp_path, "notes.txt", "hello\nworld".encode())

    assert parsed.parser == "plain_text"
    assert parsed.page_count == 1
    assert parsed.pages[0].text == "hello\nworld"
    assert parsed.pages[0].char_count == len("hello\nworld")
    assert parsed.total_chars == len("hello\nworld")
    assert str(tmp_path) not in parsed.model_dump_json()


@pytest.mark.parametrize("filename", ["notes.md", "notes.markdown"])
def test_markdown_preserves_text(tmp_path, filename):
    text = "# Title\n- item\n```python\nprint('x')\n```"
    parsed = parse_tmp_file(tmp_path, filename, text.encode())

    assert parsed.pages[0].text == text


def test_utf8_bom_file_parses(tmp_path):
    parsed = parse_tmp_file(tmp_path, "bom.txt", b"\xef\xbb\xbfhello")

    assert parsed.pages[0].text == "hello"


def test_non_utf8_bytes_use_replacement(tmp_path):
    parsed = parse_tmp_file(tmp_path, "bad.txt", b"hello\xff")

    assert "hello" in parsed.pages[0].text
    assert "\ufffd" in parsed.pages[0].text


@pytest.mark.parametrize("content", [b"", b"   \n\t"])
def test_empty_or_blank_text_is_rejected(tmp_path, content):
    with pytest.raises(AppError) as exc_info:
        parse_tmp_file(tmp_path, "empty.txt", content)

    assert exc_info.value.error_code == "PARSED_TEXT_EMPTY"
