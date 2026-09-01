from __future__ import annotations

import json
from datetime import datetime, timezone

import pytest

from app.api.routes_documents import get_document_settings
from app.api.routes_indexing import get_index_chroma_service, get_index_embedding_service
from app.core.config import Settings
from app.main import app
from app.schemas.chunk import ChunkedDocument, ChunkMetadata, DocumentChunk
from app.schemas.document import DocumentMetadata
from app.services.chunk_store import ChunkStore
from app.services.document_store import DocumentStore
from app.services.embedding_service import EXPECTED_BGE_M3_DENSE_DIMENSION


DOC_ID = "550e8400-e29b-41d4-a716-446655440000"


class FakeEmbeddingService:
    model_name = "BAAI/bge-m3"

    def embed_texts(self, texts):
        return [[0.1] * EXPECTED_BGE_M3_DENSE_DIMENSION for _ in texts]


class FakeChromaService:
    def __init__(self):
        self.upserts = []
        self.deleted = []
        self.ids = []

    def upsert_chunks(self, **kwargs):
        self.upserts.append(kwargs)
        self.ids = kwargs["ids"]

    def delete_document(self, document_id):
        self.deleted.append(document_id)
        self.ids = []
        return 1

    def get_document_ids(self, document_id):
        return self.ids


@pytest.fixture
def temp_indexing_app(tmp_path):
    settings = Settings(
        upload_dir=str(tmp_path / "uploads"),
        parsed_dir=str(tmp_path / "parsed"),
        chunks_dir=str(tmp_path / "chunks"),
        chroma_persist_dir=str(tmp_path / "chroma"),
        documents_metadata_path=str(tmp_path / "documents" / "metadata.json"),
    )
    chroma = FakeChromaService()
    app.dependency_overrides[get_document_settings] = lambda: settings
    app.dependency_overrides[get_index_embedding_service] = lambda: FakeEmbeddingService()
    app.dependency_overrides[get_index_chroma_service] = lambda: chroma
    try:
        yield settings, chroma
    finally:
        app.dependency_overrides.pop(get_document_settings, None)
        app.dependency_overrides.pop(get_index_embedding_service, None)
        app.dependency_overrides.pop(get_index_chroma_service, None)


def now():
    return datetime.now(timezone.utc).isoformat()


def add_document(settings, *, status="chunked"):
    timestamp = now()
    DocumentStore(settings.documents_metadata_file).add_document(
        DocumentMetadata(
            document_id=DOC_ID,
            original_filename="notes.txt",
            stored_filename="stored_notes.txt",
            file_ext=".txt",
            mime_type="text/plain",
            file_size=5,
            status=status,
            created_at=timestamp,
            updated_at=timestamp,
            chunk_file=f"{DOC_ID}.json",
        )
    )


def save_chunks(settings):
    timestamp = now()
    chunk = DocumentChunk(
        chunk_id=f"{DOC_ID}_000000",
        document_id=DOC_ID,
        chunk_index=0,
        page_number=1,
        text="hello",
        char_count=5,
        start_char=0,
        end_char=5,
        metadata=ChunkMetadata(
            original_filename="notes.txt",
            stored_filename="stored_notes.txt",
            file_ext=".txt",
            page_number=1,
        ),
    )
    ChunkStore(settings.chunks_path).save_chunked_document(
        ChunkedDocument(
            document_id=DOC_ID,
            original_filename="notes.txt",
            stored_filename="stored_notes.txt",
            file_ext=".txt",
            source_status="parsed",
            status="chunked",
            chunk_size=800,
            chunk_overlap=120,
            chunk_count=1,
            chunks=[chunk],
            created_at=timestamp,
            updated_at=timestamp,
        )
    )


def test_index_document_api(client, temp_indexing_app):
    settings, chroma = temp_indexing_app
    add_document(settings)
    save_chunks(settings)

    response = client.post(f"/api/documents/{DOC_ID}/index")

    assert response.status_code == 200
    data = response.json()
    assert data["document_id"] == DOC_ID
    assert data["status"] == "indexed"
    assert data["collection"] == "rag_chunks_v2"
    assert data["embedding_model"] == "BAAI/bge-m3"
    assert data["embedding_dimension"] == EXPECTED_BGE_M3_DENSE_DIMENSION
    assert data["indexed_chunk_count"] == 1
    payload = json.dumps(data, ensure_ascii=False)
    assert "embeddings" not in payload
    assert str(settings.chunks_path) not in payload
    assert "DEEPSEEK_API_KEY" not in payload
    assert "traceback" not in payload.lower()
    assert len(chroma.upserts[0]["embeddings"][0]) == EXPECTED_BGE_M3_DENSE_DIMENSION


def test_index_missing_chunks_returns_error(client, temp_indexing_app):
    settings, _ = temp_indexing_app
    add_document(settings)

    response = client.post(f"/api/documents/{DOC_ID}/index")

    assert response.status_code == 404
    assert response.json()["error_code"] == "CHUNKS_NOT_FOUND"


def test_index_invalid_document_id_returns_error(client, temp_indexing_app):
    response = client.post("/api/documents/not-a-uuid/index")

    assert response.status_code == 400
    assert response.json()["error_code"] == "INVALID_DOCUMENT_ID"


def test_list_indexed_documents_reads_metadata(client, temp_indexing_app):
    settings, chroma = temp_indexing_app
    add_document(settings, status="indexed")
    store = DocumentStore(settings.documents_metadata_file)
    store.update_document(DOC_ID, {"indexed_chunk_count": 1, "embedding_model": "BAAI/bge-m3", "indexed_at": now()})

    response = client.get("/api/documents/indexed")

    assert response.status_code == 200
    assert response.json()["count"] == 1
    assert response.json()["documents"][0]["document_id"] == DOC_ID
    assert chroma.upserts == []
    assert chroma.deleted == []


def test_delete_document_index_api(client, temp_indexing_app):
    settings, chroma = temp_indexing_app
    add_document(settings, status="indexed")

    response = client.delete(f"/api/documents/{DOC_ID}/index")

    assert response.status_code == 200
    assert response.json()["deleted_vector_count"] == 1
    assert chroma.deleted == [DOC_ID]
    assert client.get("/api/documents/indexed").json()["count"] == 0
