from uuid import UUID

import pytest

from app.core.config import Settings
from app.core.exceptions import AppError
from app.schemas.rag import RagChatResponse, RagSource
from app.services.rag_log_service import RagLogService
from tests.test_rag_answer_service import enhanced_response


def make_settings(tmp_path, **overrides):
    values = {
        "rag_logs_path": str(tmp_path / "logs" / "rag.jsonl"),
        "rag_logs_max_answer_chars": 4,
        "rag_logs_max_source_preview_chars": 5,
    }
    values.update(overrides)
    return Settings(**values)


def make_response():
    return RagChatResponse(
        answer="abcdefgh",
        original_question="question",
        standalone_query="standalone",
        query_was_rewritten=True,
        use_query_condense=True,
        retrieval_top_n=20,
        rerank_top_k=5,
        use_rerank=True,
        used_reranker=True,
        sources=[
            RagSource(
                source_id="1",
                chunk_id="c1",
                document_id="doc1",
                retrieval_distance=0.1,
                retrieval_rank=1,
                rerank_score=2.0,
                rerank_rank=1,
                text_preview="preview text",
                metadata={"possible_prompt_injection": True},
            ),
            RagSource(
                source_id="2",
                chunk_id="c2",
                document_id="doc1",
                retrieval_distance=0.2,
                retrieval_rank=2,
                rerank_score=None,
                rerank_rank=2,
                text_preview="unknown scan",
                metadata={},
            ),
        ],
        model="deepseek-v4-flash",
        usage={
            "prompt_tokens": 10,
            "completion_tokens": 2,
            "total_tokens": 12,
            "raw_response": "secret",
        },
        latency_ms=9,
        warnings=["WARN"],
    )


def test_rag_log_write_defaults_to_metadata_only(tmp_path):
    settings = make_settings(tmp_path)
    service = RagLogService(settings)
    assert not settings.rag_logs_file.exists()

    record = service.write(make_response(), enhanced_response())

    UUID(record.log_id)
    assert settings.rag_logs_file.is_file()
    assert record.content_logged is False
    assert record.original_question is None
    assert record.standalone_query is None
    assert record.answer is None
    assert record.final_source_previews == []
    assert len(record.final_source_ids) == len(record.final_chunk_ids)
    assert len(record.candidate_chunk_ids) == len(record.retrieval_distances)
    assert len(record.reranked_chunk_ids) == len(record.rerank_scores)
    assert record.usage == {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12}
    assert record.possible_prompt_injection_source_count == 1
    assert record.prompt_injection_scan_missing_source_count == 1
    serialized = settings.rag_logs_file.read_text(encoding="utf-8")
    assert "abcdefgh" not in serialized
    assert "preview text" not in serialized
    for forbidden in ("raw_response", "embeddings", "api_key", "traceback"):
        assert forbidden not in serialized.lower()


def test_rag_log_content_is_opt_in_and_truncated(tmp_path):
    service = RagLogService(
        make_settings(tmp_path, rag_log_content_enabled=True)
    )

    record = service.write(make_response(), enhanced_response())

    assert record.content_logged is True
    assert record.original_question == "question"
    assert record.standalone_query == "standalone"
    assert record.answer == "abcd"
    assert record.final_source_previews == ["previ", "unkno"]


def test_rag_log_read_skips_invalid_jsonl_line(tmp_path):
    settings = make_settings(tmp_path)
    service = RagLogService(settings)
    record = service.write(make_response(), enhanced_response())
    with settings.rag_logs_file.open("a", encoding="utf-8") as file:
        file.write("not-json\n")

    result = service.list_logs(None, 0)

    assert result.total == 1
    assert result.logs[0].log_id == record.log_id


def test_rag_log_settings_are_validated(tmp_path):
    with pytest.raises(AppError) as error:
        RagLogService(make_settings(tmp_path, rag_logs_list_max_limit=201))

    assert error.value.error_code == "RAG_LOGS_CONFIG_OUT_OF_RANGE"
