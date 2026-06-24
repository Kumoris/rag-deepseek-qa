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
    }
    assert expected_fields.issubset(data.keys())
    assert data["embedding_model"] == "BAAI/bge-m3"
    assert data["reranker_model"] == "BAAI/bge-reranker-v2-m3"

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

