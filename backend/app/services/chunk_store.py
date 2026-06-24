from __future__ import annotations

import json
from pathlib import Path

from app.core.exceptions import AppError
from app.schemas.chunk import ChunkedDocument
from app.utils.file_utils import ensure_safe_path
from app.utils.id_utils import validate_document_id


class ChunkStore:
    def __init__(self, chunks_dir: Path):
        self.chunks_dir = chunks_dir

    def get_chunk_path(self, document_id: str) -> Path:
        safe_id = validate_document_id(document_id)
        return ensure_safe_path(self.chunks_dir, self.chunks_dir / f"{safe_id}.json")

    def save_chunked_document(self, chunked_document: ChunkedDocument) -> Path:
        chunk_path = self.get_chunk_path(chunked_document.document_id)
        try:
            chunk_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = chunk_path.with_suffix(".tmp")
            tmp_path.write_text(
                json.dumps(chunked_document.model_dump(), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            tmp_path.replace(chunk_path)
            return chunk_path
        except Exception as exc:
            raise AppError(
                message="Failed to save chunks.",
                status_code=500,
                error_code="CHUNK_STORE_ERROR",
            ) from exc

    def load_chunked_document(self, document_id: str) -> ChunkedDocument | None:
        chunk_path = self.get_chunk_path(document_id)
        if not chunk_path.exists():
            return None
        try:
            return ChunkedDocument(**json.loads(chunk_path.read_text(encoding="utf-8")))
        except Exception as exc:
            raise AppError(
                message="Failed to read chunks.",
                status_code=500,
                error_code="CHUNK_STORE_ERROR",
            ) from exc

    def delete_chunked_document(self, document_id: str) -> bool:
        chunk_path = self.get_chunk_path(document_id)
        if not chunk_path.exists():
            return False
        chunk_path.unlink()
        return True
