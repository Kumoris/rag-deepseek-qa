from pathlib import Path

from app.core.config import Settings, ensure_runtime_directories


def test_ensure_runtime_directories_uses_configured_paths(tmp_path):
    settings = Settings(
        upload_dir=str(tmp_path / "uploads"),
        parsed_dir=str(tmp_path / "parsed"),
        chunks_dir=str(tmp_path / "chunks"),
        chroma_persist_dir=str(tmp_path / "chroma"),
        documents_metadata_path=str(tmp_path / "documents" / "metadata.json"),
        conversation_db_path=str(tmp_path / "conversations" / "app.sqlite3"),
        rag_logs_path=str(tmp_path / "logs" / "rag.jsonl"),
    )

    ensure_runtime_directories(settings)

    for name in ("uploads", "parsed", "chunks", "chroma", "documents", "conversations", "logs"):
        assert (tmp_path / name).is_dir()

    backend_data = Path(__file__).resolve().parents[1] / "data"
    assert not backend_data.exists()
