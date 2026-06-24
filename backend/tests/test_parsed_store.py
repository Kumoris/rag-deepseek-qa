from datetime import datetime, timezone

from app.schemas.parsed_document import ParsedDocument, ParsedPage
from app.services.parsed_store import ParsedDocumentStore


DOC_ID = "550e8400-e29b-41d4-a716-446655440000"


def make_parsed_document():
    now = datetime.now(timezone.utc).isoformat()
    return ParsedDocument(
        document_id=DOC_ID,
        original_filename="notes.txt",
        stored_filename="doc_notes.txt",
        file_ext=".txt",
        status="parsed",
        parser="plain_text",
        page_count=1,
        total_chars=5,
        pages=[ParsedPage(page_number=1, text="hello", char_count=5)],
        created_at=now,
        updated_at=now,
    )


def test_get_parsed_path(tmp_path):
    store = ParsedDocumentStore(tmp_path)

    assert store.get_parsed_path(DOC_ID) == (tmp_path / f"{DOC_ID}.json").resolve()


def test_get_parsed_path_rejects_bad_id(tmp_path):
    store = ParsedDocumentStore(tmp_path)

    for bad_id in ["../evil", "/etc/passwd"]:
        try:
            store.get_parsed_path(bad_id)
        except Exception as exc:
            assert exc.error_code == "INVALID_DOCUMENT_ID"


def test_save_load_delete_parsed_document(tmp_path):
    store = ParsedDocumentStore(tmp_path)
    parsed = make_parsed_document()

    path = store.save_parsed_document(parsed)
    loaded = store.load_parsed_document(DOC_ID)

    assert path.exists()
    assert loaded == parsed
    assert str(tmp_path) not in path.read_text(encoding="utf-8")
    assert not path.with_suffix(".tmp").exists()
    assert store.delete_parsed_document(DOC_ID) is True
    assert store.load_parsed_document(DOC_ID) is None
    assert store.delete_parsed_document(DOC_ID) is False
