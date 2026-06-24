from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from pathlib import Path

from app.core.exceptions import AppError
from app.schemas.document import DocumentMetadata


_METADATA_LOCK = threading.Lock()


class DocumentStore:
    # ponytail: JSON store is single-process MVP; move to SQLite/PostgreSQL for multi-process writes.
    def __init__(self, metadata_path: Path):
        self.metadata_path = metadata_path

    def list_documents(self) -> list[DocumentMetadata]:
        return self._read_documents()

    def get_document(self, document_id: str) -> DocumentMetadata | None:
        return next(
            (doc for doc in self._read_documents() if doc.document_id == document_id),
            None,
        )

    def add_document(self, metadata: DocumentMetadata) -> DocumentMetadata:
        with _METADATA_LOCK:
            documents = self._read_documents()
            documents.append(metadata)
            self._write_documents(documents)
        return metadata

    def update_document(self, document_id: str, updates: dict) -> DocumentMetadata:
        with _METADATA_LOCK:
            documents = self._read_documents()
            for index, document in enumerate(documents):
                if document.document_id == document_id:
                    data = document.model_dump()
                    data.update(updates)
                    data["updated_at"] = datetime.now(timezone.utc).isoformat()
                    updated = DocumentMetadata(**data)
                    documents[index] = updated
                    self._write_documents(documents)
                    return updated

        raise AppError(
            message="Document not found.",
            status_code=404,
            error_code="DOCUMENT_NOT_FOUND",
        )

    def delete_document(self, document_id: str) -> bool:
        with _METADATA_LOCK:
            documents = self._read_documents()
            kept = [doc for doc in documents if doc.document_id != document_id]
            if len(kept) == len(documents):
                return False
            self._write_documents(kept)
        return True

    def _read_documents(self) -> list[DocumentMetadata]:
        if not self.metadata_path.exists():
            return []

        try:
            data = json.loads(self.metadata_path.read_text(encoding="utf-8"))
            return [DocumentMetadata(**item) for item in data]
        except Exception as exc:
            raise AppError(
                message="Failed to read document metadata.",
                status_code=500,
                error_code="DOCUMENT_STORE_ERROR",
            ) from exc

    def _write_documents(self, documents: list[DocumentMetadata]) -> None:
        try:
            self.metadata_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = self.metadata_path.with_suffix(".tmp")
            payload = [doc.model_dump() for doc in documents]
            tmp_path.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            tmp_path.replace(self.metadata_path)
        except Exception as exc:
            raise AppError(
                message="Failed to write document metadata.",
                status_code=500,
                error_code="DOCUMENT_STORE_ERROR",
            ) from exc
