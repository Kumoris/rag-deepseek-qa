from pydantic import BaseModel


class PublicConfigResponse(BaseModel):
    app_name: str
    app_version: str
    env: str

    deepseek_api_docs_url: str
    chat_model: str
    embedding_model: str
    reranker_model: str

    max_upload_size_mb: int

    chunk_size: int
    chunk_overlap: int

    retrieval_top_n: int
    rerank_top_k: int
    rerank_enabled: bool

    query_condense_enabled: bool
    query_condense_history_turns: int
    query_condense_model: str

    has_deepseek_api_key: bool
    rag_log_content_enabled: bool
    rag_logs_api_enabled: bool
    rag_allow_unsafe_sources: bool
    rag_require_valid_citations: bool
    retrieval_max_distance: float | None
    rerank_min_score: float | None
