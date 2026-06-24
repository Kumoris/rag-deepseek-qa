from __future__ import annotations

import json
from pathlib import Path

from app.core.exceptions import AppError
from app.schemas.parsed_document import ParsedDocument
from app.utils.file_utils import ensure_safe_path
from app.utils.id_utils import validate_document_id


class ParsedDocumentStore:
    def __init__(self, parsed_dir: Path):
        self.parsed_dir = parsed_dir

    def get_parsed_path(self, document_id: str) -> Path:
        safe_id = validate_document_id(document_id)
        return ensure_safe_path(self.parsed_dir, self.parsed_dir / f"{safe_id}.json")

    def save_parsed_document(self, parsed_document: ParsedDocument) -> Path:
        parsed_path = self.get_parsed_path(parsed_document.document_id)
        try:
            parsed_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = parsed_path.with_suffix(".tmp")
            tmp_path.write_text(
                json.dumps(parsed_document.model_dump(), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            tmp_path.replace(parsed_path)
            return parsed_path
        except Exception as exc:
            raise AppError(
                message="Failed to save parsed document.",
                status_code=500,
                error_code="PARSED_STORE_ERROR",
            ) from exc

    def load_parsed_document(self, document_id: str) -> ParsedDocument | None:
        parsed_path = self.get_parsed_path(document_id)
        if not parsed_path.exists():
            return None
        try:
            return ParsedDocument(**json.loads(parsed_path.read_text(encoding="utf-8")))
        except Exception as exc:
            raise AppError(
                message="Failed to read parsed document.",
                status_code=500,
                error_code="PARSED_STORE_ERROR",
            ) from exc

    def delete_parsed_document(self, document_id: str) -> bool:
        parsed_path = self.get_parsed_path(document_id)
        if not parsed_path.exists():
            return False
        parsed_path.unlink()
        return True
