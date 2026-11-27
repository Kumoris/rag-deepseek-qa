from datetime import datetime, timezone

import json
import subprocess
from pathlib import Path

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


def make_pdf_metadata(filename="doc.pdf"):
    now = datetime.now(timezone.utc).isoformat()
    return DocumentMetadata(
        document_id=DOC_ID,
        original_filename=filename,
        stored_filename=filename,
        file_ext=".pdf",
        mime_type="application/pdf",
        file_size=1,
        status="uploaded",
        created_at=now,
        updated_at=now,
    )


def make_visual_kit(tmp_path):
    kit_dir = tmp_path / "PDF-Extract-Kit"
    script = kit_dir / "project" / "pdf2markdown" / "scripts" / "run_project.py"
    script.parent.mkdir(parents=True)
    script.write_text("print('fake')", encoding="utf-8")
    return kit_dir


def parse_visual_pdf(tmp_path, monkeypatch, fake_run):
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir()
    (upload_dir / "doc.pdf").write_bytes(b"%PDF fake")
    kit_dir = make_visual_kit(tmp_path)
    settings = Settings(
        upload_dir=str(upload_dir),
        pdf_parse_backend="visual",
        visual_pdf_extract_kit_dir=str(kit_dir),
    )
    monkeypatch.setattr(document_parser.subprocess, "run", fake_run)
    return parse_document_file(
        document_metadata=make_pdf_metadata(),
        settings=settings,
    )


def test_pdf_parses_pages(tmp_path, monkeypatch):
    parsed = parse_pdf(tmp_path, monkeypatch, FakeReader)

    assert parsed.parser == "pypdf"
    assert parsed.page_count == 3
    assert [page.page_number for page in parsed.pages] == [1, 2, 3]
    assert [page.text for page in parsed.pages] == ["one", "", "three"]
    assert parsed.total_chars == len("one") + len("three")


def test_pdf_auto_without_visual_config_uses_pypdf(tmp_path, monkeypatch):
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir()
    (upload_dir / "doc.pdf").write_bytes(b"%PDF fake")
    settings = Settings(upload_dir=str(upload_dir), pdf_parse_backend="auto")
    monkeypatch.setattr(document_parser, "_pdf_reader_class", lambda: FakeReader)

    parsed = parse_document_file(
        document_metadata=make_pdf_metadata(),
        settings=settings,
    )

    assert parsed.parser == "pypdf"


def test_pdf_auto_with_visual_config_merges_pypdf_and_visual(tmp_path, monkeypatch):
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir()
    (upload_dir / "doc.pdf").write_bytes(b"%PDF fake")
    kit_dir = make_visual_kit(tmp_path)
    settings = Settings(
        upload_dir=str(upload_dir),
        pdf_parse_backend="auto",
        visual_pdf_extract_kit_dir=str(kit_dir),
    )
    monkeypatch.setattr(document_parser, "_pdf_reader_class", lambda: FakeReader)

    def fake_run(command, **kwargs):
        config = json.loads(Path(command[-1]).read_text(encoding="utf-8"))
        input_file = next(Path(config["inputs"]).glob("*.pdf"))
        output_dir = Path(config["outputs"])
        (output_dir / f"{input_file.stem}.json").write_text(
            json.dumps(
                [
                    {
                        "layout_dets": [
                            {"category_type": "title", "text": "标题", "poly": [0, 0]},
                            {"category_type": "plain text", "text": "视觉 OCR 内容", "poly": [0, 10]},
                        ]
                    }
                ],
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(document_parser.subprocess, "run", fake_run)

    parsed = parse_document_file(
        document_metadata=make_pdf_metadata(),
        settings=settings,
    )

    assert parsed.parser == document_parser.HYBRID_PARSER_NAME
    assert parsed.page_count == 3
    assert "one" in parsed.pages[0].text
    assert "# 标题" in parsed.pages[0].text
    assert "视觉 OCR 内容" in parsed.pages[0].text
    assert parsed.pages[2].text == "three"


def test_visual_pdf_without_config_is_rejected(tmp_path):
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir()
    (upload_dir / "doc.pdf").write_bytes(b"%PDF fake")
    settings = Settings(upload_dir=str(upload_dir), pdf_parse_backend="visual")

    with pytest.raises(AppError) as exc_info:
        parse_document_file(
            document_metadata=make_pdf_metadata(),
            settings=settings,
        )

    assert exc_info.value.error_code == "VISUAL_PARSER_NOT_CONFIGURED"


def test_visual_pdf_parser_reads_json_pages(tmp_path, monkeypatch):
    captured_config = {}

    def fake_run(command, **kwargs):
        config = json.loads(Path(command[-1]).read_text(encoding="utf-8"))
        captured_config.update(config)
        input_file = next(Path(config["inputs"]).glob("*.pdf"))
        output_dir = Path(config["outputs"])
        (output_dir / f"{input_file.stem}.json").write_text(
            json.dumps(
                [
                    {
                        "layout_dets": [
                            {"category_type": "title", "text": "标题", "poly": [0, 0]},
                            {"category_type": "plain text", "text": "视觉 OCR 内容", "poly": [0, 10]},
                            {"category_type": "isolated", "latex": "x^2", "poly": [0, 20]},
                            {"category_type": "table", "text": "| 年份 | 收入 |", "poly": [0, 30]},
                        ]
                    }
                ],
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(command, 0)

    parsed = parse_visual_pdf(tmp_path, monkeypatch, fake_run)

    assert parsed.parser == "visual_pdf_extract_kit"
    assert parsed.page_count == 1
    assert "# 标题" in parsed.pages[0].text
    assert "视觉 OCR 内容" in parsed.pages[0].text
    assert "x^2" in parsed.pages[0].text
    assert "| 年份 | 收入 |" in parsed.pages[0].text
    assert captured_config["tasks"]["table_parsing"]["model"] == "table_parsing_struct_eqtable"


def test_visual_pdf_timeout_is_wrapped(tmp_path, monkeypatch):
    def fake_run(command, **kwargs):
        raise subprocess.TimeoutExpired(command, timeout=1)

    with pytest.raises(AppError) as exc_info:
        parse_visual_pdf(tmp_path, monkeypatch, fake_run)

    assert exc_info.value.error_code == "VISUAL_PARSER_TIMEOUT"


def test_visual_pdf_nonzero_exit_is_wrapped(tmp_path, monkeypatch):
    def fake_run(command, **kwargs):
        return subprocess.CompletedProcess(command, 2)

    with pytest.raises(AppError) as exc_info:
        parse_visual_pdf(tmp_path, monkeypatch, fake_run)

    assert exc_info.value.error_code == "VISUAL_PARSER_FAILED"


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
