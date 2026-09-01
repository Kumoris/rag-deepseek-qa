import pytest
from pydantic import ValidationError

from app.core.config import Settings


def test_chunk_size_must_exceed_overlap():
    with pytest.raises(ValidationError):
        Settings(chunk_size=100, chunk_overlap=200)


def test_rerank_top_k_can_exceed_retrieval_top_n():
    settings = Settings(retrieval_top_n=3, rerank_top_k=5)

    assert settings.rerank_top_k == 5


def test_rag_temperature_range():
    with pytest.raises(ValidationError):
        Settings(rag_temperature=3.0)


def test_query_condense_temperature_range():
    with pytest.raises(ValidationError):
        Settings(query_condense_temperature=3.0)


def test_embedding_model_is_fixed_to_versioned_collection():
    with pytest.raises(ValidationError):
        Settings(embedding_model="another-model")
