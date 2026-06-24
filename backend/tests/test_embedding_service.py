from __future__ import annotations

import numpy as np
import pytest

from app.core.exceptions import AppError
from app.services import embedding_service as embedding_module
from app.services.embedding_service import (
    EXPECTED_BGE_M3_DENSE_DIMENSION,
    MAX_EMBEDDING_BATCH_SIZE,
    EmbeddingService,
)


class FakeSentenceTransformer:
    instances = 0

    def __init__(self, model_name: str):
        FakeSentenceTransformer.instances += 1
        self.model_name = model_name
        self.encode_calls = 0

    def encode(
        self,
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    ):
        self.encode_calls += 1
        assert convert_to_numpy is True
        assert normalize_embeddings is True
        assert show_progress_bar is False
        return np.array(
            [[np.float32(0.001)] * EXPECTED_BGE_M3_DENSE_DIMENSION for _ in texts],
            dtype=np.float32,
        )


class FakeWrongDimSentenceTransformer:
    def __init__(self, model_name: str):
        self.model_name = model_name

    def encode(
        self,
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    ):
        return np.array([[np.float32(0.001)] * 512 for _ in texts], dtype=np.float32)


class FakeWrongCountSentenceTransformer:
    def __init__(self, model_name: str):
        self.model_name = model_name

    def encode(
        self,
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    ):
        return np.array(
            [[np.float32(0.001)] * EXPECTED_BGE_M3_DENSE_DIMENSION],
            dtype=np.float32,
        )


class FakeLoadFailureSentenceTransformer:
    def __init__(self, model_name: str):
        raise RuntimeError("load failed")


class FakeEncodeFailureSentenceTransformer:
    def __init__(self, model_name: str):
        self.model_name = model_name

    def encode(self, *args, **kwargs):
        raise RuntimeError("encode failed")


@pytest.fixture(autouse=True)
def reset_fake_instances():
    FakeSentenceTransformer.instances = 0


def patch_sentence_transformer(monkeypatch, fake_class):
    monkeypatch.setattr(
        embedding_module,
        "_sentence_transformer_class",
        lambda: fake_class,
    )


def test_embed_texts_returns_python_float_lists(monkeypatch):
    patch_sentence_transformer(monkeypatch, FakeSentenceTransformer)
    service = EmbeddingService("BAAI/bge-m3")

    assert FakeSentenceTransformer.instances == 0

    embeddings = service.embed_texts(["hello"])

    assert FakeSentenceTransformer.instances == 1
    assert isinstance(embeddings, list)
    assert len(embeddings) == 1
    assert len(embeddings[0]) == EXPECTED_BGE_M3_DENSE_DIMENSION
    assert isinstance(embeddings[0][0], float)


def test_embed_text_returns_one_vector(monkeypatch):
    patch_sentence_transformer(monkeypatch, FakeSentenceTransformer)
    service = EmbeddingService("BAAI/bge-m3")

    vector = service.embed_text("hello")

    assert len(vector) == EXPECTED_BGE_M3_DENSE_DIMENSION
    assert isinstance(vector[0], float)


def test_model_loads_once_for_multiple_calls(monkeypatch):
    patch_sentence_transformer(monkeypatch, FakeSentenceTransformer)
    service = EmbeddingService("BAAI/bge-m3")

    service.embed_texts(["hello"])
    first_model = service.get_model()
    service.embed_texts(["world"])

    assert FakeSentenceTransformer.instances == 1
    assert service.get_model() is first_model
    assert first_model.encode_calls == 2


@pytest.mark.parametrize(
    ("texts", "error_code"),
    [
        ([], "EMBEDDING_BATCH_EMPTY"),
        ("hello", "EMBEDDING_BATCH_EMPTY"),
        (["   "], "EMBEDDING_TEXT_EMPTY"),
        ([123], "EMBEDDING_TEXT_EMPTY"),
        (["x"] * (MAX_EMBEDDING_BATCH_SIZE + 1), "EMBEDDING_BATCH_TOO_LARGE"),
    ],
)
def test_embed_texts_validates_input(monkeypatch, texts, error_code):
    patch_sentence_transformer(monkeypatch, FakeSentenceTransformer)
    service = EmbeddingService("BAAI/bge-m3")

    with pytest.raises(AppError) as exc_info:
        service.embed_texts(texts)

    assert exc_info.value.error_code == error_code
    assert FakeSentenceTransformer.instances == 0


def test_dimension_mismatch_raises_app_error(monkeypatch):
    patch_sentence_transformer(monkeypatch, FakeWrongDimSentenceTransformer)
    service = EmbeddingService("BAAI/bge-m3")

    with pytest.raises(AppError) as exc_info:
        service.embed_texts(["hello"])

    assert exc_info.value.error_code == "EMBEDDING_DIMENSION_MISMATCH"


def test_result_count_mismatch_raises_app_error(monkeypatch):
    patch_sentence_transformer(monkeypatch, FakeWrongCountSentenceTransformer)
    service = EmbeddingService("BAAI/bge-m3")

    with pytest.raises(AppError) as exc_info:
        service.embed_texts(["hello", "world"])

    assert exc_info.value.error_code == "EMBEDDING_RESULT_COUNT_MISMATCH"


def test_model_load_failure_raises_app_error(monkeypatch):
    patch_sentence_transformer(monkeypatch, FakeLoadFailureSentenceTransformer)
    service = EmbeddingService("BAAI/bge-m3")

    with pytest.raises(AppError) as exc_info:
        service.embed_texts(["hello"])

    assert exc_info.value.error_code == "EMBEDDING_MODEL_LOAD_FAILED"


def test_encode_failure_raises_app_error(monkeypatch):
    patch_sentence_transformer(monkeypatch, FakeEncodeFailureSentenceTransformer)
    service = EmbeddingService("BAAI/bge-m3")

    with pytest.raises(AppError) as exc_info:
        service.embed_texts(["hello"])

    assert exc_info.value.error_code == "EMBEDDING_ENCODE_FAILED"


def test_global_service_is_lightweight_and_reused(monkeypatch):
    patch_sentence_transformer(monkeypatch, FakeSentenceTransformer)
    monkeypatch.setattr(embedding_module, "_embedding_service", None)

    first = embedding_module.get_embedding_service()
    second = embedding_module.get_embedding_service()

    assert first is second
    assert first.model_name == "BAAI/bge-m3"
    assert FakeSentenceTransformer.instances == 0

