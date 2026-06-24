from __future__ import annotations

import pytest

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
)
from app.services.embedding_service import EXPECTED_BGE_M3_DENSE_DIMENSION
from app.services.retrieval_service import RetrievalService


class FakeEmbeddingService:
    model_name = "BAAI/bge-m3"

    def __init__(self, *, dimension=EXPECTED_BGE_M3_DENSE_DIMENSION):
        self.dimension = dimension
        self.queries = []

    def embed_text(self, query: str) -> list[float]:
        self.queries.append(query)
        return [0.1] * self.dimension


class FakeCollection:
    def __init__(self, result):
        self.result = result
        self.query_kwargs = None

    def query(self, **kwargs):
        self.query_kwargs = kwargs
        return self.result


class FakeChromaService:
    def __init__(self, result):
        self.collection = FakeCollection(result)

    def get_collection(self):
        return self.collection


def settings(**kwargs) -> Settings:
    defaults = {
        "upload_dir": "C:/tmp/uploads",
        "parsed_dir": "C:/tmp/parsed",
        "chunks_dir": "C:/tmp/chunks",
        "chroma_persist_dir": "C:/tmp/chroma",
        "documents_metadata_path": "C:/tmp/documents/metadata.json",
    }
    defaults.update(kwargs)
    return Settings(**defaults)


def make_service(result, *, embedding=None, app_settings=None):
    embedding = embedding or FakeEmbeddingService()
    service = RetrievalService(
        settings=app_settings or settings(),
        embedding_service=embedding,
        chroma_service=FakeChromaService(result),
    )
    return service, embedding, service.chroma_service.collection


def normal_result():
    return {
        "ids": [["doc1_000000", "doc1_000001"]],
        "documents": [["文本 A", "文本 B"]],
        "metadatas": [[
            {
                "document_id": "doc1",
                "chunk_id": "doc1_000000",
                "chunk_index": 0,
                "page_number": 1,
                "original_filename": "C:/unsafe/a.pdf",
                "stored_filename": "C:/unsafe/doc1_a.pdf",
                "file_ext": ".pdf",
                "char_count": 800,
                "start_char": 0,
                "end_char": 800,
                "embedding_model": "BAAI/bge-m3",
                "embedding_dimension": 1024,
                "possible_prompt_injection": True,
                "upload_path": "C:/secret/upload.pdf",
            },
            {
                "document_id": "doc1",
                "chunk_id": "doc1_000001",
                "chunk_index": 1,
                "page_number": 1,
                "original_filename": "b.pdf",
                "stored_filename": "doc1_b.pdf",
                "file_ext": ".pdf",
                "char_count": 600,
                "start_char": 800,
                "end_char": 1400,
                "embedding_model": "BAAI/bge-m3",
                "embedding_dimension": 1024,
            },
        ]],
        "distances": [[0.12, 0.34]],
    }


def test_search_uses_embedding_and_chroma_query_embeddings():
    service, embedding, collection = make_service(normal_result())

    response = service.search("什么是 RAG？", top_n=2)

    assert embedding.queries == ["什么是 RAG？"]
    assert collection.query_kwargs["query_embeddings"] == [[0.1] * EXPECTED_BGE_M3_DENSE_DIMENSION]
    assert "query_texts" not in collection.query_kwargs
    assert collection.query_kwargs["n_results"] == 2
    assert collection.query_kwargs["include"] == ["documents", "metadatas", "distances"]
    assert response.candidates[0].retrieval_rank == 1
    assert response.candidates[1].retrieval_rank == 2
    assert response.candidates[0].retrieval_distance == 0.12
    assert response.candidates[0].metadata["original_filename"] == "a.pdf"
    assert response.candidates[0].metadata["stored_filename"] == "doc1_a.pdf"
    assert "upload_path" not in response.candidates[0].metadata
    assert response.candidates[0].metadata["possible_prompt_injection"] is True
    assert response.warnings == []


def test_non_boolean_prompt_injection_metadata_is_filtered():
    result = normal_result()
    result["metadatas"][0][0]["possible_prompt_injection"] = "true"
    service, _, _ = make_service(result)

    response = service.search("query", top_n=2)

    assert "possible_prompt_injection" not in response.candidates[0].metadata


def test_blank_query_and_bad_settings_top_n_raise_app_error():
    service, _, _ = make_service(normal_result())
    with pytest.raises(AppError) as empty_error:
        service.search("   ")
    assert empty_error.value.error_code == "RETRIEVAL_QUERY_EMPTY"

    bad_service, _, _ = make_service(normal_result(), app_settings=settings(retrieval_top_n=101))
    with pytest.raises(AppError) as top_n_error:
        bad_service.search("query")
    assert top_n_error.value.error_code == "RETRIEVAL_TOP_N_OUT_OF_RANGE"


def test_query_embedding_dimension_is_validated():
    service, _, _ = make_service(normal_result(), embedding=FakeEmbeddingService(dimension=512))

    with pytest.raises(AppError) as exc_info:
        service.search("query")

    assert exc_info.value.error_code == "EMBEDDING_DIMENSION_MISMATCH"


def test_result_shape_mismatch_raises_app_error():
    service, _, _ = make_service({
        "ids": [["id1", "id2"]],
        "documents": [["text"]],
        "metadatas": [[{}, {}]],
        "distances": [[0.1, 0.2]],
    })

    with pytest.raises(AppError) as exc_info:
        service.search("query")

    assert exc_info.value.error_code == "RETRIEVAL_RESULT_SHAPE_INVALID"


def test_empty_raw_results_return_warning():
    service, _, _ = make_service({"ids": [[]], "documents": [[]], "metadatas": [[]], "distances": [[]]})

    response = service.search("query", top_n=5)

    assert response.top_n == 5
    assert response.candidates == []
    assert response.warnings == [NO_RETRIEVAL_RESULTS]


def test_candidate_filtering_and_warning_order():
    result = {
        "ids": [["id0", "id1", "id2", "id3", "id4"]],
        "documents": [["ok", "missing distance", None, "metadata none", "metadata invalid"]],
        "metadatas": [[
            {"document_id": "doc", "chunk_id": "different", "chunk_index": 0, "page_number": 1},
            {"document_id": "doc", "chunk_id": "id1", "chunk_index": 1},
            {"document_id": "doc", "chunk_id": "id2", "chunk_index": 2},
            None,
            "bad-metadata",
        ]],
        "distances": [[0.1, None, 0.3, 0.4, 0.5]],
    }
    service, _, _ = make_service(result)

    response = service.search("query", top_n=5)

    assert response.top_n == 5
    assert [candidate.chunk_id for candidate in response.candidates] == ["id0", "id3", "id4"]
    assert [candidate.retrieval_rank for candidate in response.candidates] == [1, 2, 3]
    assert response.candidates[1].document_id is None
    assert response.candidates[1].chunk_index is None
    assert response.warnings == [
        RETRIEVAL_METADATA_CHUNK_ID_MISMATCH,
        RETRIEVAL_DISTANCE_MISSING,
        RETRIEVAL_TEXT_MISSING,
        RETRIEVAL_METADATA_MISSING_DOCUMENT_ID,
        RETRIEVAL_METADATA_MISSING_CHUNK_INDEX,
        RETRIEVAL_METADATA_INVALID_TYPE,
    ]


def test_all_filtered_does_not_add_no_results_warning():
    service, _, _ = make_service({
        "ids": [["id1", "id2"]],
        "documents": [["text", None]],
        "metadatas": [[{}, {}]],
        "distances": [[None, 0.2]],
    })

    response = service.search("query", top_n=5)

    assert response.candidates == []
    assert response.warnings == [RETRIEVAL_DISTANCE_MISSING, RETRIEVAL_TEXT_MISSING]
