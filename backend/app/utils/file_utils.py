from __future__ import annotations

import re
from pathlib import Path

from app.core.exceptions import AppError


ALLOWED_EXTENSIONS = {".pdf", ".txt", ".md", ".markdown"}


def validate_file_extension(filename: str) -> str:
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise AppError(
            message="Unsupported file type.",
            status_code=400,
            error_code="UNSUPPORTED_FILE_TYPE",
        )
    return ext


def sanitize_filename(filename: str) -> str:
    name = (filename or "").replace("\\", "/").split("/")[-1].strip()
    name = re.sub(r"[^\w. -]", "", name, flags=re.UNICODE).strip(" .")
    return name or "document"


def build_stored_filename(document_id: str, original_filename: str) -> str:
    safe_id = sanitize_filename(document_id).replace(" ", "-")
    safe_name = sanitize_filename(original_filename)
    return f"{safe_id}_{safe_name}"


def ensure_safe_path(base_dir: Path, target_path: Path) -> Path:
    base = base_dir.resolve()
    target = target_path.resolve()
    try:
        target.relative_to(base)
    except ValueError as exc:
        raise AppError(
            message="Invalid file path.",
            status_code=400,
            error_code="INVALID_FILE_PATH",
        ) from exc
    return target
