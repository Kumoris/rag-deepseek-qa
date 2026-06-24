from datetime import datetime, timezone

from app.schemas.chunk import ChunkedDocument, ChunkMetadata, DocumentChunk
from app.services.chunk_store import ChunkStore


DOC_ID = "550e8400-e29b-41d4-a716-446655440000"


def make_chunked_document():
    now = datetime.now(timezone.utc).isoformat()
    return ChunkedDocument(
        document_id=DOC_ID,
        original_filename="notes.txt",
        stored_filename="doc_notes.txt",
        file_ext=".txt",
        source_status="parsed",
        status="chunked",
        chunk_size=4,
        chunk_overlap=1,
        chunk_count=1,
        chunks=[
            DocumentChunk(
                chunk_id=f"{DOC_ID}_000000",
                document_id=DOC_ID,
                chunk_index=0,
                page_number=1,
                text="test",
                char_count=4,
                start_char=0,
                end_char=4,
                metadata=ChunkMetadata(
                    original_filename="notes.txt",
                    stored_filename="doc_notes.txt",
                    file_ext=".txt",
                    page_number=1,
                ),
            )
        ],
        created_at=now,
        updated_at=now,
    )


def test_get_chunk_path(tmp_path):
    store = ChunkStore(tmp_path)

    assert store.get_chunk_path(DOC_ID) == (tmp_path / f"{DOC_ID}.json").resolve()


def test_get_chunk_path_rejects_bad_id(tmp_path):
    store = ChunkStore(tmp_path)

    for bad_id in ["../evil", "/etc/passwd"]:
        try:
            store.get_chunk_path(bad_id)
        except Exception as exc:
            assert exc.error_code == "INVALID_DOCUMENT_ID"


def test_save_load_delete_chunked_document(tmp_path):
    store = ChunkStore(tmp_path)
    chunked = make_chunked_document()

    path = store.save_chunked_document(chunked)
    loaded = store.load_chunked_document(DOC_ID)

    assert path.exists()
    assert loaded == chunked
    assert str(tmp_path) not in path.read_text(encoding="utf-8")
    assert not path.with_suffix(".tmp").exists()
    assert store.delete_chunked_document(DOC_ID) is True
    assert store.load_chunked_document(DOC_ID) is None
    assert store.delete_chunked_document(DOC_ID) is False
