def test_public_config(client):
    response = client.get("/api/config/public")
    data = response.json()

    assert response.status_code == 200

    expected_fields = {
        "app_name",
        "app_version",
        "env",
        "chat_model",
        "embedding_model",
        "reranker_model",
        "retrieval_top_n",
        "rerank_top_k",
        "rerank_enabled",
        "query_condense_enabled",
        "has_deepseek_api_key",
        "rag_log_content_enabled",
        "rag_logs_api_enabled",
        "rag_allow_unsafe_sources",
        "rag_require_valid_citations",
        "retrieval_max_distance",
        "rerank_min_score",
    }
    assert expected_fields.issubset(data.keys())
    assert data["embedding_model"] == "BAAI/bge-m3"
    assert data["reranker_model"] == "BAAI/bge-reranker-v2-m3"
    assert data["rag_log_content_enabled"] is False
    assert data["rag_logs_api_enabled"] is False
    assert data["rag_allow_unsafe_sources"] is False
    assert data["rag_require_valid_citations"] is True
    assert data["retrieval_max_distance"] is None
    assert data["rerank_min_score"] is None

    forbidden_fields = {
        "deepseek_api_key",
        "DEEPSEEK_API_KEY",
        "api_key",
        "secret",
        "upload_path",
        "sqlite_path",
        "chroma_persist_path",
    }
    assert forbidden_fields.isdisjoint(data.keys())

    for value in data.values():
        if isinstance(value, str):
            assert "RAG知识问答系统" not in value
            assert "rag-deepseek-qa" not in value
            assert "\\" not in value
