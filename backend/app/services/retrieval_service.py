from __future__ import annotations

from pathlib import Path
from typing import Any

from app.core.config import Settings
from app.core.exceptions import AppError
from app.schemas.retrieval import (
    NO_RETRIEVAL_RESULTS,
    RETRIEVAL_DISTANCE_MISSING,
    RETRIEVAL_METADATA_CHUNK_ID_MISMATCH,
    RETRIEVAL_METADATA_INVALID_TYPE,
    RETRIEVAL_METADATA_MISSING_CHUNK_INDEX,
    RETRIEVAL_METADATA_MISSING_DOCUMENT_ID,
    RETRIEVAL_TEXT_MISSING,
    RETRIEVAL_TOP_N_MAX,
    RETRIEVAL_TOP_N_MIN,
    RetrievalSearchResponse,
    RetrievedChunk,
)
from app.services.chroma_service import CHROMA_COLLECTION_NAME, ChromaService
from app.services.embedding_service import EXPECTED_BGE_M3_DENSE_DIMENSION, EmbeddingService


ALLOWED_RETRIEVAL_METADATA_KEYS = {
    "chunk_id",
    "document_id",
    "chunk_index",
    "page_number",
    "original_filename",
    "stored_filename",
    "file_ext",
    "char_count",
    "start_char",
    "end_char",
    "embedding_model",
    "embedding_dimension",
    "indexed_at",
    "source_type",
    "possible_prompt_injection",
}
_FILENAME_KEYS = {"original_filename", "stored_filename"}


class RetrievalService:
    def __init__(
        self,
        *,
        settings: Settings,
        embedding_service: EmbeddingService,
        chroma_service: ChromaService,
    ):
        self.settings = settings
        self.embedding_service = embedding_service
        self.chroma_service = chroma_service

    def search(self, query: str, top_n: int | None = None) -> RetrievalSearchResponse:
        if not isinstance(query, str) or not query.strip():
            raise AppError("Retrieval query cannot be empty.", 400, "RETRIEVAL_QUERY_EMPTY")

        resolved_top_n = self._resolve_top_n(top_n)
        query_embedding = self.embedding_service.embed_text(query)
        if len(query_embedding) != EXPECTED_BGE_M3_DENSE_DIMENSION:
            raise AppError("Embedding dimension mismatch.", 500, "EMBEDDING_DIMENSION_MISMATCH")

        result = self._query_chroma(query_embedding, resolved_top_n)
        candidates, warnings = self._build_candidates(result)

        return RetrievalSearchResponse(
            query=query,
            top_n=resolved_top_n,
            embedding_model=self.embedding_service.model_name,
            embedding_dimension=EXPECTED_BGE_M3_DENSE_DIMENSION,
            collection=CHROMA_COLLECTION_NAME,
            candidates=candidates,
            warnings=list(dict.fromkeys(warnings)),
        )

    def _resolve_top_n(self, top_n: int | None) -> int:
        resolved = top_n if top_n is not None else self.settings.retrieval_top_n
        if not (RETRIEVAL_TOP_N_MIN <= resolved <= RETRIEVAL_TOP_N_MAX):
            raise AppError("retrieval_top_n must be between 1 and 100.", 400, "RETRIEVAL_TOP_N_OUT_OF_RANGE")
        return resolved

    def _query_chroma(self, query_embedding: list[float], top_n: int) -> dict[str, Any]:
        try:
            return self.chroma_service.get_collection().query(
                query_embeddings=[query_embedding],
                n_results=top_n,
                include=["documents", "metadatas", "distances"],
            )
        except AppError:
            raise
        except Exception as exc:
            raise AppError("Failed to query ChromaDB.", 503, "CHROMA_QUERY_FAILED") from exc

    def _build_candidates(self, result: dict[str, Any]) -> tuple[list[RetrievedChunk], list[str]]:
        ids = self._first_result_group(result, "ids")
        documents = self._first_result_group(result, "documents")
        metadatas = self._first_result_group(result, "metadatas")
        distances = self._first_result_group(result, "distances")
        lengths = {len(ids), len(documents), len(metadatas), len(distances)}
        if len(lengths) != 1:
            raise AppError("Retrieval result shape is invalid.", 500, "RETRIEVAL_RESULT_SHAPE_INVALID")

        warnings: list[str] = []
        if not ids:
            return [], [NO_RETRIEVAL_RESULTS]

        candidates: list[RetrievedChunk] = []
        for chunk_id, text, raw_metadata, distance in zip(ids, documents, metadatas, distances):
            if distance is None:
                warnings.append(RETRIEVAL_DISTANCE_MISSING)
                continue
            if text is None:
                warnings.append(RETRIEVAL_TEXT_MISSING)
                continue
            sanitized_metadata, metadata_warnings = self._sanitize_metadata(raw_metadata)
            warnings.extend(metadata_warnings)

            metadata_chunk_id = sanitized_metadata.get("chunk_id")
            if metadata_chunk_id is not None and metadata_chunk_id != chunk_id:
                warnings.append(RETRIEVAL_METADATA_CHUNK_ID_MISMATCH)
            if "document_id" not in sanitized_metadata:
                warnings.append(RETRIEVAL_METADATA_MISSING_DOCUMENT_ID)
            if "chunk_index" not in sanitized_metadata:
                warnings.append(RETRIEVAL_METADATA_MISSING_CHUNK_INDEX)

            candidates.append(
                RetrievedChunk(
                    chunk_id=str(chunk_id),
                    document_id=sanitized_metadata.get("document_id"),
                    chunk_index=sanitized_metadata.get("chunk_index"),
                    page_number=sanitized_metadata.get("page_number"),
                    text=str(text),
                    retrieval_distance=float(distance),
                    retrieval_rank=len(candidates) + 1,
                    metadata=sanitized_metadata,
                )
            )
        return candidates, warnings

    def _first_result_group(self, result: dict[str, Any], key: str) -> list[Any]:
        value = result.get(key)
        if not isinstance(value, list):
            raise AppError("Retrieval result shape is invalid.", 500, "RETRIEVAL_RESULT_SHAPE_INVALID")
        if not value:
            return []
        first = value[0]
        if first is None:
            return []
        if not isinstance(first, list):
            raise AppError("Retrieval result shape is invalid.", 500, "RETRIEVAL_RESULT_SHAPE_INVALID")
        return first

    def _sanitize_metadata(self, raw_metadata: Any) -> tuple[dict[str, Any], list[str]]:
        if raw_metadata is None:
            return {}, []
        if not isinstance(raw_metadata, dict):
            return {}, [RETRIEVAL_METADATA_INVALID_TYPE]

        sanitized: dict[str, Any] = {}
        for key, value in raw_metadata.items():
            if key not in ALLOWED_RETRIEVAL_METADATA_KEYS or value is None:
                continue
            if key == "possible_prompt_injection":
                if isinstance(value, bool):
                    sanitized[key] = value
                continue
            if key in _FILENAME_KEYS:
                filename = self._safe_filename(value)
                if filename:
                    sanitized[key] = filename
                continue
            if isinstance(value, str | int | float | bool):
                sanitized[key] = value
        return sanitized, []

    def _safe_filename(self, value: Any) -> str | None:
        if not isinstance(value, str):
            return None
        name = Path(value.replace("\\", "/")).name
        return name or None
