from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def test_frontend_maps_security_quality_warnings_and_reprocessing_guards():
    ui = (PROJECT_ROOT / "frontend/src/components/ui.tsx").read_text(encoding="utf-8")
    processing = (PROJECT_ROOT / "frontend/src/pages/ProcessingPage.tsx").read_text(
        encoding="utf-8"
    )
    types = (PROJECT_ROOT / "frontend/src/api/types.ts").read_text(encoding="utf-8")

    for warning in (
        "RAG_SOURCE_POSSIBLE_PROMPT_INJECTION_EXCLUDED",
        "RAG_SOURCE_PROMPT_INJECTION_SCAN_MISSING_EXCLUDED",
        "RETRIEVAL_DISTANCE_THRESHOLD_FILTERED",
        "RERANK_SCORE_THRESHOLD_FILTERED",
        "RAG_NO_SOURCE_PASSED_QUALITY_GATE",
        "RAG_ANSWER_REJECTED_INVALID_CITATION",
    ):
        assert warning in ui

    assert "window.confirm" in processing
    assert 'const canChunk = selected ? ["parsed", "chunked", "indexed"]' in processing
    assert 'const canIndex = selected ? ["chunked", "indexed"]' in processing
    assert "content_logged: boolean" in types
    assert "original_question: string | null" in types
    assert "answer: string | null" in types
