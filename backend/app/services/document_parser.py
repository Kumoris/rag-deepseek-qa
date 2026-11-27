from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.core.config import Settings
from app.core.exceptions import AppError
from app.schemas.document import DocumentMetadata
from app.schemas.parsed_document import ParsedDocument, ParsedPage
from app.utils.file_utils import ensure_safe_path


VISUAL_PARSER_NAME = "visual_pdf_extract_kit"
HYBRID_PARSER_NAME = "pypdf_visual_pdf_extract_kit"
logger = logging.getLogger(__name__)


def _pdf_reader_class():
    from pypdf import PdfReader

    return PdfReader


def parse_text_file(file_path: Path) -> list[ParsedPage]:
    try:
        raw = file_path.read_bytes()
        try:
            text = raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = raw.decode("utf-8", errors="replace")
    except Exception as exc:
        raise AppError(
            message="Failed to parse text file.",
            status_code=400,
            error_code="TEXT_PARSE_ERROR",
        ) from exc

    return [ParsedPage(page_number=1, text=text, char_count=len(text))]


def parse_markdown_file(file_path: Path) -> list[ParsedPage]:
    return parse_text_file(file_path)


def parse_pdf_file(file_path: Path) -> list[ParsedPage]:
    try:
        from pypdf.errors import PdfReadError
    except Exception:
        PdfReadError = Exception

    try:
        reader = _pdf_reader_class()(str(file_path))
        pages = reader.pages
        parsed_pages = []
        for index, page in enumerate(pages, start=1):
            text = page.extract_text() or ""
            parsed_pages.append(
                ParsedPage(page_number=index, text=text, char_count=len(text))
            )
        return parsed_pages
    except PdfReadError as exc:
        raise AppError(
            message="Failed to parse PDF file.",
            status_code=400,
            error_code="PDF_PARSE_ERROR",
        ) from exc
    except Exception as exc:
        raise AppError(
            message="Failed to parse PDF file.",
            status_code=400,
            error_code="PDF_PARSE_ERROR",
        ) from exc


def _visual_pdf_paths(settings: Settings) -> tuple[Path, Path] | None:
    kit_dir = settings.visual_pdf_extract_kit_path
    if kit_dir is None:
        return None
    script = kit_dir / "project" / "pdf2markdown" / "scripts" / "run_project.py"
    if not kit_dir.is_dir() or not script.is_file():
        return None
    return kit_dir, script


def _resolve_pdf_parser(settings: Settings) -> str:
    if settings.pdf_parse_backend == "pypdf":
        return "pypdf"
    visual_configured = _visual_pdf_paths(settings) is not None
    if settings.pdf_parse_backend == "auto":
        return HYBRID_PARSER_NAME if visual_configured else "pypdf"
    if visual_configured:
        return VISUAL_PARSER_NAME
    raise AppError(
        message="Visual PDF parser is not configured.",
        status_code=400,
        error_code="VISUAL_PARSER_NOT_CONFIGURED",
    )


def parse_visual_pdf_file(file_path: Path, *, settings: Settings) -> list[ParsedPage]:
    paths = _visual_pdf_paths(settings)
    if paths is None:
        raise AppError(
            message="Visual PDF parser is not configured.",
            status_code=400,
            error_code="VISUAL_PARSER_NOT_CONFIGURED",
        )
    kit_dir, script = paths

    try:
        with tempfile.TemporaryDirectory(prefix="visual-pdf-") as tmp:
            tmp_path = Path(tmp)
            input_dir = tmp_path / "input"
            output_dir = tmp_path / "output"
            input_dir.mkdir()
            output_dir.mkdir()
            input_file = input_dir / f"{file_path.stem}.pdf"
            shutil.copy2(file_path, input_file)
            config_path = tmp_path / "pdf2markdown.yaml"
            config_path.write_text(
                json.dumps(
                    _visual_pdf_config(input_dir, output_dir, kit_dir),
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            try:
                result = subprocess.run(
                    [
                        settings.visual_pdf_python,
                        str(script),
                        "--config",
                        str(config_path),
                    ],
                    cwd=kit_dir,
                    env=_visual_pdf_env(kit_dir),
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=settings.visual_pdf_timeout_seconds,
                    check=False,
                )
            except subprocess.TimeoutExpired as exc:
                raise AppError(
                    message="Visual PDF parser timed out.",
                    status_code=504,
                    error_code="VISUAL_PARSER_TIMEOUT",
                ) from exc

            if result.returncode != 0:
                logger.error(
                    "Visual PDF parser failed with code %s. stderr=%r stdout=%r",
                    result.returncode,
                    result.stderr[-1000:],
                    result.stdout[-1000:],
                )
                raise AppError(
                    message="Visual PDF parser failed.",
                    status_code=502,
                    error_code="VISUAL_PARSER_FAILED",
                )

            json_path = output_dir / f"{input_file.stem}.json"
            md_path = output_dir / f"{input_file.stem}.md"
            if json_path.is_file():
                return _visual_pages_from_json(json_path)
            if md_path.is_file():
                return _visual_pages_from_markdown(md_path)
    except AppError:
        raise
    except Exception as exc:
        raise AppError(
            message="Visual PDF parser failed.",
            status_code=502,
            error_code="VISUAL_PARSER_FAILED",
        ) from exc

    raise AppError(
        message="Visual PDF parser did not produce markdown.",
        status_code=502,
        error_code="VISUAL_PARSER_OUTPUT_MISSING",
    )


def _visual_pdf_config(input_dir: Path, output_dir: Path, kit_dir: Path) -> dict[str, Any]:
    models_dir = Path("pdf_extract_kit") / "models"
    return {
        "inputs": str(input_dir),
        "outputs": str(output_dir),
        "visualize": False,
        "merge2markdown": True,
        "tasks": {
            "layout_detection": {
                "model": "layout_detection_yolo",
                "model_config": {
                    "img_size": 1024,
                    "conf_thres": 0.25,
                    "iou_thres": 0.45,
                    "model_path": str(models_dir / "Layout" / "YOLO" / "doclayout_yolo_ft.pt"),
                },
            },
            "formula_detection": {
                "model": "formula_detection_yolo",
                "model_config": {
                    "img_size": 1280,
                    "conf_thres": 0.25,
                    "iou_thres": 0.45,
                    "batch_size": 1,
                    "model_path": str(models_dir / "MFD" / "YOLO" / "yolo_v8_ft.pt"),
                },
            },
            "formula_recognition": {
                "model": "formula_recognition_unimernet",
                "model_config": {
                    "batch_size": 128,
                    "cfg_path": str(Path("pdf_extract_kit") / "configs" / "unimernet.yaml"),
                    "model_path": str(models_dir / "MFR" / "unimernet_tiny"),
                },
            },
            "ocr": {
                "model": "ocr_ppocr",
                "model_config": {
                    "lang": "ch",
                    "show_log": False,
                    "use_gpu": False,
                    "enable_mkldnn": False,
                    "use_mkldnn": False,
                    "use_angle_cls": False,
                    "det_model_dir": str(models_dir / "OCR" / "PaddleOCR" / "det" / "ch_PP-OCRv4_det"),
                    "rec_model_dir": str(models_dir / "OCR" / "PaddleOCR" / "rec" / "ch_PP-OCRv4_rec"),
                    "det_db_box_thresh": 0.3,
                },
            },
            "table_parsing": {
                "model": "table_parsing_struct_eqtable",
                "model_config": {
                    "model_path": str(models_dir / "TabRec" / "StructEqTable"),
                    "max_new_tokens": 768,
                    "max_time": 20,
                    "output_format": "markdown",
                    "lmdeploy": False,
                    "flash_attn": False,
                    "max_image_patches": 6,
                },
            },
        },
    }


def _visual_pdf_env(kit_dir: Path) -> dict[str, str]:
    env = os.environ.copy()
    local_home = kit_dir / "outputs" / ".local_home"
    env.update(
        {
            "PYTHONIOENCODING": "utf-8",
            "HOME": str(local_home),
            "USERPROFILE": str(local_home),
            "YOLO_CONFIG_DIR": str(kit_dir / "outputs" / ".yolo_config"),
            "MPLCONFIGDIR": str(kit_dir / "outputs" / ".matplotlib"),
            "HF_HOME": str(kit_dir / "outputs" / ".hf_home"),
            "TORCH_HOME": str(kit_dir / "outputs" / ".torch_home"),
            "NO_ALBUMENTATIONS_UPDATE": "1",
            "UNIMERNET_INFERENCE_ONLY": "1",
        }
    )
    return env


def _visual_pages_from_json(json_path: Path) -> list[ParsedPage]:
    try:
        raw_pages = json.loads(json_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise AppError(
            message="Visual PDF parser output is invalid.",
            status_code=502,
            error_code="VISUAL_PARSER_OUTPUT_INVALID",
        ) from exc

    if not isinstance(raw_pages, list):
        raise AppError(
            message="Visual PDF parser output is invalid.",
            status_code=502,
            error_code="VISUAL_PARSER_OUTPUT_INVALID",
        )

    pages = []
    for index, page in enumerate(raw_pages, start=1):
        text = _page_markdown(page)
        pages.append(ParsedPage(page_number=index, text=text, char_count=len(text)))
    _ensure_non_empty_text(pages)
    return pages


def _visual_pages_from_markdown(md_path: Path) -> list[ParsedPage]:
    text = md_path.read_text(encoding="utf-8")
    pages = [ParsedPage(page_number=1, text=text, char_count=len(text))]
    _ensure_non_empty_text(pages)
    return pages


def _page_markdown(page: Any) -> str:
    if not isinstance(page, dict):
        return ""
    blocks = page.get("layout_dets")
    if not isinstance(blocks, list):
        return ""
    lines = []
    for block in sorted(blocks, key=_block_order):
        if not isinstance(block, dict):
            continue
        category = str(block.get("category_type") or "")
        text = block.get("text") if isinstance(block.get("text"), str) else ""
        latex = block.get("latex") if isinstance(block.get("latex"), str) else ""
        content = text or latex
        if not content.strip():
            continue
        if category == "title":
            lines.append(f"# {content.strip()}")
        elif category in {
            "table",
            "plain text",
            "text",
            "figure_caption",
            "table_caption",
            "table_footnote",
            "formula_caption",
        }:
            lines.append(content.strip())
        elif category in {"inline", "isolated", "isolate_formula"}:
            lines.append(latex.strip() or content.strip())
    return "\n\n".join(lines)


def _block_order(block: Any) -> int:
    if not isinstance(block, dict) or not isinstance(block.get("poly"), list):
        return 0
    poly = block["poly"]
    if len(poly) < 2:
        return 0
    try:
        return int(float(poly[1]) * 3000 + float(poly[0]))
    except (TypeError, ValueError):
        return 0


def _ensure_non_empty_text(pages: list[ParsedPage]) -> None:
    combined_text = "\n".join(page.text for page in pages)
    if not combined_text.strip():
        raise AppError(
            message="Parsed text is empty.",
            status_code=422,
            error_code="PARSED_TEXT_EMPTY",
        )


def parse_hybrid_pdf_file(file_path: Path, *, settings: Settings) -> list[ParsedPage]:
    return _merge_pdf_pages(
        parse_pdf_file(file_path),
        parse_visual_pdf_file(file_path, settings=settings),
    )


def _merge_pdf_pages(pypdf_pages: list[ParsedPage], visual_pages: list[ParsedPage]) -> list[ParsedPage]:
    pypdf_by_page = {page.page_number: page for page in pypdf_pages}
    visual_by_page = {page.page_number: page for page in visual_pages}
    pages = []

    # ponytail: page-level merge only; add block-level dedupe if duplicate chunks become noisy.
    for page_number in sorted(pypdf_by_page.keys() | visual_by_page.keys()):
        parts: list[str] = []
        for page in (pypdf_by_page.get(page_number), visual_by_page.get(page_number)):
            if page is not None:
                _append_unique_page_text(parts, page.text)
        text = "\n\n".join(parts)
        pages.append(ParsedPage(page_number=page_number, text=text, char_count=len(text)))
    return pages


def _append_unique_page_text(parts: list[str], text: str) -> None:
    stripped = text.strip()
    if not stripped:
        return
    normalized = " ".join(stripped.split())
    if normalized and all(normalized != " ".join(part.split()) for part in parts):
        parts.append(stripped)


def parse_document_file(
    *,
    document_metadata: DocumentMetadata,
    settings: Settings,
) -> ParsedDocument:
    target_path = settings.upload_path / document_metadata.stored_filename
    safe_path = ensure_safe_path(settings.upload_path, target_path)
    if not safe_path.exists():
        raise AppError(
            message="Document file not found.",
            status_code=404,
            error_code="DOCUMENT_FILE_NOT_FOUND",
        )

    if document_metadata.file_ext == ".pdf":
        parser = _resolve_pdf_parser(settings)
        if parser == HYBRID_PARSER_NAME:
            pages = parse_hybrid_pdf_file(safe_path, settings=settings)
        elif parser == VISUAL_PARSER_NAME:
            pages = parse_visual_pdf_file(safe_path, settings=settings)
        else:
            pages = parse_pdf_file(safe_path)
    elif document_metadata.file_ext in {".txt", ".md", ".markdown"}:
        parser = "plain_text"
        pages = parse_markdown_file(safe_path)
    else:
        raise AppError(
            message="Unsupported file type.",
            status_code=400,
            error_code="UNSUPPORTED_FILE_TYPE",
        )

    _ensure_non_empty_text(pages)
    now = datetime.now(timezone.utc).isoformat()
    total_chars = sum(page.char_count for page in pages)

    return ParsedDocument(
        document_id=document_metadata.document_id,
        original_filename=document_metadata.original_filename,
        stored_filename=document_metadata.stored_filename,
        file_ext=document_metadata.file_ext,
        status="parsed",
        parser=parser,
        page_count=len(pages),
        total_chars=total_chars,
        pages=pages,
        created_at=now,
        updated_at=now,
    )

