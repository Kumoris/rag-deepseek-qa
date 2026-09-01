from __future__ import annotations

import threading
from typing import Any

from app.core.config import SUPPORTED_EMBEDDING_DIMENSION, Settings, get_settings
from app.core.exceptions import AppError


EXPECTED_BGE_M3_DENSE_DIMENSION = SUPPORTED_EMBEDDING_DIMENSION
MAX_EMBEDDING_BATCH_SIZE = 128


def _sentence_transformer_class() -> type[Any]:
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer


class EmbeddingService:
    def __init__(self, model_name: str):
        self.model_name = model_name
        self._model: Any | None = None
        self._load_lock = threading.Lock()

    def get_model(self) -> Any:
        if self._model is None:
            with self._load_lock:
                if self._model is None:
                    try:
                        self._model = _sentence_transformer_class()(self.model_name)
                    except Exception as exc:
                        raise AppError(
                            message="Failed to load embedding model.",
                            status_code=503,
                            error_code="EMBEDDING_MODEL_LOAD_FAILED",
                        ) from exc

        return self._model

    def embed_text(self, text: str) -> list[float]:
        return self.embed_texts([text])[0]

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        self._validate_texts(texts)

        try:
            encoded = self.get_model().encode(
                texts,
                convert_to_numpy=True,
                # Step 8 must pair these normalized vectors with ChromaDB cosine space.
                normalize_embeddings=True,
                show_progress_bar=False,
            )
        except AppError:
            raise
        except Exception as exc:
            raise AppError(
                message="Failed to encode embeddings.",
                status_code=503,
                error_code="EMBEDDING_ENCODE_FAILED",
            ) from exc

        embeddings = self._to_python_float_lists(encoded)
        self._validate_embeddings_shape(embeddings, len(texts))
        return embeddings

    def _validate_texts(self, texts: list[str]) -> None:
        if not isinstance(texts, list) or not texts:
            raise AppError(
                message="Embedding batch cannot be empty.",
                status_code=400,
                error_code="EMBEDDING_BATCH_EMPTY",
            )
        if len(texts) > MAX_EMBEDDING_BATCH_SIZE:
            raise AppError(
                message=f"Embedding batch cannot exceed {MAX_EMBEDDING_BATCH_SIZE} texts.",
                status_code=400,
                error_code="EMBEDDING_BATCH_TOO_LARGE",
            )
        for text in texts:
            if not isinstance(text, str) or not text.strip():
                raise AppError(
                    message="Embedding text cannot be empty.",
                    status_code=400,
                    error_code="EMBEDDING_TEXT_EMPTY",
                )

    def _to_python_float_lists(self, encoded: Any) -> list[list[float]]:
        raw = encoded.tolist() if hasattr(encoded, "tolist") else encoded
        return [[float(value) for value in vector] for vector in raw]

    def _validate_embeddings_shape(
        self,
        embeddings: list[list[float]],
        expected_count: int,
    ) -> None:
        if len(embeddings) != expected_count:
            raise AppError(
                message="Embedding result count does not match input count.",
                status_code=500,
                error_code="EMBEDDING_RESULT_COUNT_MISMATCH",
            )

        for vector in embeddings:
            if len(vector) != EXPECTED_BGE_M3_DENSE_DIMENSION:
                raise AppError(
                    message=(
                        "Embedding dimension mismatch; expected "
                        f"{EXPECTED_BGE_M3_DENSE_DIMENSION}."
                    ),
                    status_code=500,
                    error_code="EMBEDDING_DIMENSION_MISMATCH",
                )


_embedding_service: EmbeddingService | None = None
_embedding_service_lock = threading.Lock()


def get_embedding_service(settings: Settings | None = None) -> EmbeddingService:
    global _embedding_service

    resolved_settings = settings or get_settings()
    if (
        _embedding_service is None
        or _embedding_service.model_name != resolved_settings.embedding_model
    ):
        with _embedding_service_lock:
            if (
                _embedding_service is None
                or _embedding_service.model_name != resolved_settings.embedding_model
            ):
                _embedding_service = EmbeddingService(resolved_settings.embedding_model)

    return _embedding_service

