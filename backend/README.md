# Backend

FastAPI 后端提供文档处理、Embedding、ChromaDB indexing、Dense Retrieval、Reranker、Query Condensation、RAG Answer、SQLite Conversation 和安全 RAG Logs。

## 启动

在 `backend/` 目录运行：

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

`.env` 位于项目根目录，不在 `backend/`。相对 data 路径也以项目根目录为基准。

## 主要 API

- `GET /health`
- `GET /api/config/public`
- `POST /api/documents/upload`
- `POST /api/documents/{document_id}/parse`
- `POST /api/documents/{document_id}/chunk`
- `POST /api/documents/{document_id}/index`
- `POST /api/retrieval/search`
- `POST /api/chat/rag`
- `GET /api/conversations`
- `GET /api/logs/rag`
- `GET /api/logs/rag/{log_id}`

Embedding、reranker 和 Chroma client 均 lazy 初始化。普通 import 和默认测试不会下载模型、加载大模型或调用 DeepSeek。

## 安全日志

日志默认写到项目根目录 `data/logs/rag_logs.jsonl`，只保存安全白名单字段。Answer 和 source previews 会按配置截断；不保存 API key、完整 prompt/context、embedding、raw SDK response、traceback 或服务器路径。

会话先在 SQLite transaction 中提交，随后独立 best-effort 写日志。日志失败只在 RAG 响应中追加 `RAG_LOG_WRITE_FAILED`，不回滚会话。

## Prompt Injection 标记

Indexing 时写入 `possible_prompt_injection` boolean。旧索引缺失该字段表示未扫描，需要重新 index。风险或未扫描 source 只产生 warning，不会被删除，也不会阻断答案。

## 测试

```powershell
.venv\Scripts\Activate.ps1
.\.venv\Scripts\python.exe -m pytest
```

测试使用 fake/mock 和 `tmp_path`，不访问真实 DeepSeek、Chroma runtime 数据或模型网络。
