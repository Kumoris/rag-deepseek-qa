import json
import threading
from datetime import datetime, timezone

from app.schemas.document import DocumentMetadata
from app.services.document_store import DocumentStore


def make_document_metadata(document_id="doc-1"):
    now = datetime.now(timezone.utc).isoformat()
    return DocumentMetadata(
        document_id=document_id,
        original_filename=f"{document_id}.txt",
        stored_filename=f"{document_id}_{document_id}.txt",
        file_ext=".txt",
        mime_type="text/plain",
        file_size=5,
        status="uploaded",
        created_at=now,
        updated_at=now,
    )


def test_document_store_empty_when_metadata_missing(tmp_path):
    store = DocumentStore(tmp_path / "metadata.json")

    assert store.list_documents() == []


def test_document_store_add_get_delete(tmp_path):
    store = DocumentStore(tmp_path / "metadata.json")
    metadata = make_document_metadata()

    store.add_document(metadata)

    assert store.get_document("doc-1") == metadata
    assert store.delete_document("doc-1") is True
    assert store.get_document("doc-1") is None
    assert store.delete_document("doc-1") is False


def test_document_store_uses_json_without_paths(tmp_path):
    metadata_path = tmp_path / "metadata.json"
    store = DocumentStore(metadata_path)

    store.add_document(make_document_metadata())

    data = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert data[0]["stored_filename"] == "doc-1_doc-1.txt"
    assert "saved_path" not in data[0]
    assert str(tmp_path) not in str(data[0])
    assert not metadata_path.with_suffix(".tmp").exists()


def test_document_store_multiple_adds_do_not_overwrite(tmp_path):
    store = DocumentStore(tmp_path / "metadata.json")

    store.add_document(make_document_metadata("doc-1"))
    store.add_document(make_document_metadata("doc-2"))

    assert {doc.document_id for doc in store.list_documents()} == {"doc-1", "doc-2"}


def test_document_store_concurrent_adds_do_not_lose_records(tmp_path):
    store = DocumentStore(tmp_path / "metadata.json")

    def add_one(i: int):
        store.add_document(make_document_metadata(document_id=f"doc-{i}"))

    threads = [threading.Thread(target=add_one, args=(i,)) for i in range(10)]

    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    docs = store.list_documents()

    assert len(docs) == 10
    assert {doc.document_id for doc in docs} == {f"doc-{i}" for i in range(10)}
