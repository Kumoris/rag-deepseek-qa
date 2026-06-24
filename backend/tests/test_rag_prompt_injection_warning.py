from app.schemas.rag import RagChatRequest
from app.services.rag_answer_service import (
    RAG_SOURCE_POSSIBLE_PROMPT_INJECTION,
    RAG_SOURCE_PROMPT_INJECTION_SCAN_MISSING,
)
from tests.test_rag_answer_service import (
    FakeEnhancedRetrievalService,
    enhanced_response,
    make_service,
    result_chunk,
)


def test_rag_warns_without_blocking_risk_or_unscanned_sources():
    risk = result_chunk()
    risk.metadata["possible_prompt_injection"] = True
    risk_response = make_service(
        retrieval=FakeEnhancedRetrievalService(enhanced_response(results=[risk]))
    ).answer(RagChatRequest(question="q", use_query_condense=False))

    unscanned = result_chunk()
    unscanned.metadata.pop("possible_prompt_injection")
    missing_response = make_service(
        retrieval=FakeEnhancedRetrievalService(enhanced_response(results=[unscanned]))
    ).answer(RagChatRequest(question="q", use_query_condense=False))

    assert RAG_SOURCE_POSSIBLE_PROMPT_INJECTION in risk_response.warnings
    assert risk_response.answer
    assert RAG_SOURCE_PROMPT_INJECTION_SCAN_MISSING in missing_response.warnings
    assert missing_response.answer
