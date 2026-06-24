from __future__ import annotations

from dataclasses import dataclass

from fastapi import UploadFile

from app.core.config import Settings
from app.core.exceptions import AppError
from app.utils.file_utils import (
    build_stored_filename,
    ensure_safe_path,
    sanitize_filename,
    validate_file_extension,
)


@dataclass
class SavedFileInfo:
    stored_filename: str
    file_ext: str
    mime_type: str | None
    file_size: int


async def save_upload_file(
    upload_file: UploadFile,
    *,
    document_id: str,
    settings: Settings,
) -> SavedFileInfo:
    original_filename = upload_file.filename or ""
    file_ext = validate_file_extension(original_filename)
    safe_filename = sanitize_filename(original_filename)
    stored_filename = build_stored_filename(document_id, safe_filename)
    upload_dir = settings.upload_path
    upload_dir.mkdir(parents=True, exist_ok=True)

    final_path = ensure_safe_path(upload_dir, upload_dir / stored_filename)
    tmp_path = ensure_safe_path(upload_dir, upload_dir / f".{stored_filename}.tmp")
    max_bytes = settings.max_upload_size_mb * 1024 * 1024
    chunk_size = 1024 * 1024
    total = 0

    # ponytail: sync local writes are acceptable for the 20MB MVP; use aiofiles/object storage when upload throughput matters.
    try:
        with tmp_path.open("wb") as target_file:
            while True:
                chunk = await upload_file.read(chunk_size)
                if not chunk:
                    break

                total += len(chunk)
                if total > max_bytes:
                    raise AppError(
                        message="Uploaded file is too large.",
                        status_code=413,
                        error_code="FILE_TOO_LARGE",
                    )

                target_file.write(chunk)

        if total == 0:
            raise AppError(
                message="Uploaded file is empty.",
                status_code=400,
                error_code="EMPTY_FILE",
            )

        tmp_path.replace(final_path)
    except AppError:
        tmp_path.unlink(missing_ok=True)
        raise
    except Exception as exc:
        tmp_path.unlink(missing_ok=True)
        raise AppError(
            message="Failed to save uploaded file.",
            status_code=500,
            error_code="FILE_SAVE_ERROR",
        ) from exc

    return SavedFileInfo(
        stored_filename=stored_filename,
        file_ext=file_ext,
        mime_type=upload_file.content_type,
        file_size=total,
    )
