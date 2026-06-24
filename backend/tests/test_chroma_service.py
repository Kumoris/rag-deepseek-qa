from __future__ import annotations

import sys
from types import SimpleNamespace

from app.services.chroma_service import CHROMA_COLLECTION_NAME, CHROMA_SPACE, ChromaService


class FakeCollection:
    metadata = {"hnsw:space": CHROMA_SPACE}

    def __init__(self):
        self.upsert_kwargs = None
        self.ids = []
        self.deleted_ids = []

    def upsert(self, **kwargs):
        self.upsert_kwargs = kwargs
        self.ids = kwargs["ids"]

    def get(self, where, include):
        return {"ids": self.ids}

    def delete(self, ids=None, where=None):
        self.deleted_ids = ids or []


class FakeClient:
    def __init__(self, collection):
        self.collection = collection
        self.collection_kwargs = None

    def get_or_create_collection(self, **kwargs):
        self.collection_kwargs = kwargs
        return self.collection


def test_chroma_service_creates_cosine_collection_without_default_embedding(monkeypatch, tmp_path):
    collection = FakeCollection()
    client = FakeClient(collection)
    fake_module = SimpleNamespace(PersistentClient=lambda path: client)
    monkeypatch.setitem(sys.modules, "chromadb", fake_module)

    service = ChromaService(tmp_path)
    service.get_collection()

    assert client.collection_kwargs["name"] == CHROMA_COLLECTION_NAME
    assert client.collection_kwargs["metadata"] == {"hnsw:space": CHROMA_SPACE}
    assert client.collection_kwargs["embedding_function"] is None


def test_chroma_service_upsert_passes_embeddings(monkeypatch, tmp_path):
    collection = FakeCollection()
    client = FakeClient(collection)
    monkeypatch.setitem(sys.modules, "chromadb", SimpleNamespace(PersistentClient=lambda path: client))
    service = ChromaService(tmp_path)
    embedding = [[0.1] * 1024]

    service.upsert_chunks(
        ids=["chunk-1"],
        documents=["hello"],
        embeddings=embedding,
        metadatas=[{"document_id": "doc-1"}],
    )

    assert collection.upsert_kwargs["embeddings"] == embedding
    assert collection.upsert_kwargs["documents"] == ["hello"]


def test_chroma_service_delete_gets_ids_then_deletes(monkeypatch, tmp_path):
    collection = FakeCollection()
    collection.ids = ["chunk-1", "chunk-2"]
    client = FakeClient(collection)
    monkeypatch.setitem(sys.modules, "chromadb", SimpleNamespace(PersistentClient=lambda path: client))
    service = ChromaService(tmp_path)

    deleted_count = service.delete_document("doc-1")

    assert deleted_count == 2
    assert collection.deleted_ids == ["chunk-1", "chunk-2"]
