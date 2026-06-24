from app.api.routes_rag_logs import get_rag_log_service
from app.core.config import Settings
from app.main import app
from app.services.rag_log_service import RagLogService
from tests.test_rag_log_service import make_response
from tests.test_rag_answer_service import enhanced_response


def test_rag_logs_list_and_detail_api(client, tmp_path):
    service = RagLogService(Settings(rag_logs_path=str(tmp_path / "rag.jsonl")))
    record = service.write(make_response(), enhanced_response())
    app.dependency_overrides[get_rag_log_service] = lambda: service
    try:
        listing = client.get("/api/logs/rag")
        detail = client.get(f"/api/logs/rag/{record.log_id}")
        missing = client.get("/api/logs/rag/missing")
    finally:
        app.dependency_overrides.pop(get_rag_log_service, None)

    assert listing.status_code == 200
    assert listing.json()["total"] == 1
    assert detail.status_code == 200
    assert detail.json()["log_id"] == record.log_id
    assert missing.status_code == 404
    assert missing.json()["error_code"] == "RAG_LOG_NOT_FOUND"
