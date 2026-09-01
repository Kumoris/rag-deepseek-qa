from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

from app.core.config import (
    SUPPORTED_EMBEDDING_DIMENSION,
    SUPPORTED_EMBEDDING_MODEL,
    Settings,
    get_settings,
)
from app.core.exceptions import AppError


CHROMA_COLLECTION_NAME = "rag_chunks_v2"
CHROMA_SPACE = "cosine"
CHROMA_SCHEMA_VERSION = 2


class ChromaService:
    def __init__(
        self,
        persist_dir: Path,
        *,
        embedding_model: str = SUPPORTED_EMBEDDING_MODEL,
        embedding_dimension: int = SUPPORTED_EMBEDDING_DIMENSION,
    ):
        self.persist_dir = persist_dir
        self.embedding_model = embedding_model
        self.embedding_dimension = embedding_dimension
        self._client: Any | None = None
        self._collection: Any | None = None
        self._lock = threading.RLock()

    def get_client(self) -> Any:
        if self._client is None:
            with self._lock:
                if self._client is None:
                    try:
                        import chromadb

                        self._client = chromadb.PersistentClient(path=str(self.persist_dir))
                    except Exception as exc:
                        raise AppError(
                            message="Failed to initialize ChromaDB client.",
                            status_code=503,
                            error_code="CHROMA_CLIENT_INIT_FAILED",
                        ) from exc
        return self._client

    def get_collection(self) -> Any:
        if self._collection is None:
            with self._lock:
                if self._collection is None:
                    try:
                        expected_metadata = self._collection_metadata()
                        collection = self.get_client().get_or_create_collection(
                            name=CHROMA_COLLECTION_NAME,
                            metadata=expected_metadata,
                            embedding_function=None,
                        )
                        metadata = getattr(collection, "metadata", None) or {}
                        if any(
                            metadata.get(key) != value
                            for key, value in expected_metadata.items()
                        ):
                            raise AppError(
                                message="ChromaDB collection schema does not match the application.",
                                status_code=500,
                                error_code="CHROMA_COLLECTION_SCHEMA_MISMATCH",
                            )
                        self._collection = collection
                    except AppError:
                        raise
                    except Exception as exc:
                        raise AppError(
                            message="Failed to initialize ChromaDB collection.",
                            status_code=503,
                            error_code="CHROMA_COLLECTION_INIT_FAILED",
                        ) from exc
        return self._collection

    def upsert_chunks(
        self,
        *,
        ids: list[str],
        documents: list[str],
        embeddings: list[list[float]],
        metadatas: list[dict],
    ) -> None:
        try:
            self.get_collection().upsert(
                ids=ids,
                documents=documents,
                embeddings=embeddings,
                metadatas=metadatas,
            )
        except AppError:
            raise
        except Exception as exc:
            raise AppError(
                message="Failed to upsert ChromaDB vectors.",
                status_code=503,
                error_code="CHROMA_UPSERT_FAILED",
            ) from exc

    def delete_document(self, document_id: str) -> int | None:
        try:
            collection = self.get_collection()
            result = collection.get(where={"document_id": document_id}, include=[])
            ids = result.get("ids", []) if isinstance(result, dict) else []
            if ids:
                collection.delete(ids=ids)
            return len(ids)
        except AppError:
            raise
        except Exception:
            try:
                self.get_collection().delete(where={"document_id": document_id})
                return None
            except Exception as exc:
                raise AppError(
                    message="Failed to delete ChromaDB vectors.",
                    status_code=503,
                    error_code="CHROMA_DELETE_FAILED",
                ) from exc

    def get_document_ids(self, document_id: str) -> list[str]:
        try:
            result = self.get_collection().get(
                where={"document_id": document_id},
                include=[],
            )
            ids = result.get("ids", []) if isinstance(result, dict) else []
            if not isinstance(ids, list) or any(not isinstance(item, str) for item in ids):
                raise AppError(
                    message="ChromaDB document IDs have an invalid shape.",
                    status_code=500,
                    error_code="CHROMA_DOCUMENT_IDS_INVALID",
                )
            return ids
        except AppError:
            raise
        except Exception as exc:
            raise AppError(
                message="Failed to read ChromaDB document IDs.",
                status_code=503,
                error_code="CHROMA_DOCUMENT_IDS_READ_FAILED",
            ) from exc

    def _collection_metadata(self) -> dict[str, str | int]:
        return {
            "hnsw:space": CHROMA_SPACE,
            "schema_version": CHROMA_SCHEMA_VERSION,
            "embedding_model": self.embedding_model,
            "embedding_dimension": self.embedding_dimension,
        }


_chroma_service: ChromaService | None = None
_chroma_service_lock = threading.Lock()


def get_chroma_service(settings: Settings | None = None) -> ChromaService:
    global _chroma_service

    resolved_settings = settings or get_settings()
    persist_dir = resolved_settings.chroma_persist_path
    if (
        _chroma_service is None
        or _chroma_service.persist_dir != persist_dir
        or _chroma_service.embedding_model != resolved_settings.embedding_model
    ):
        with _chroma_service_lock:
            if (
                _chroma_service is None
                or _chroma_service.persist_dir != persist_dir
                or _chroma_service.embedding_model != resolved_settings.embedding_model
            ):
                _chroma_service = ChromaService(
                    persist_dir,
                    embedding_model=resolved_settings.embedding_model,
                )
    return _chroma_service
