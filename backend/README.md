# Backend

FastAPI 后端提供文档处理、Embedding、ChromaDB indexing、Dense Retrieval、Reranker、Query Condensation、RAG Answer、SQLite Conversation 和安全 RAG Logs。

## 启动

在 `backend/` 目录运行：

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.lock.txt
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

`requirements.txt` 保留直接依赖范围，`requirements.lock.txt` 是 Python 3.11 的部署和 CI 锁定文件。

## 文档与索引一致性

状态只沿 `uploaded -> parsed -> chunked -> indexed` 前进。Parse/Chunk 先在内存完成，计算失败只记录对应 error，并保留已有有效数据。成功重做 Parse 或 Chunk 会清除下游文件和索引元数据。

索引固定写入 `rag_chunks_v2`，collection metadata 必须匹配 schema v2、`BAAI/bge-m3`、1024 维和 cosine。索引会在 embedding 全部成功后替换旧向量，并回读核对完整 ID 集合；删除、写入或核对失败时文档回退为 `chunked`。

## 安全日志

日志默认写到项目根目录 `data/logs/rag_logs.jsonl`，只保存 ID、检索/重排分数、token、延迟、模型、warning 和安全计数。问题、改写 query、答案和 source preview 默认为空；只有 `RAG_LOG_CONTENT_ENABLED=true` 时才保存截断正文。读取 API 默认以 `RAG_LOGS_API_DISABLED` 返回 404，需显式设置 `RAG_LOGS_API_ENABLED=true`。

会话先在 SQLite transaction 中提交，随后独立 best-effort 写日志。日志失败只在 RAG 响应中追加 `RAG_LOG_WRITE_FAILED`，不回滚会话。

## Prompt Injection 标记

Indexing 时写入 `possible_prompt_injection` boolean。默认只有严格为 `false` 的来源才能进入 reranker 和答案上下文；风险或未扫描来源保留在 dense diagnostics 中并被剔除。`RAG_ALLOW_UNSAFE_SOURCES=true` 仅用于显式兼容旧行为。

非固定“无法回答”答案默认必须至少包含一个合法来源编号，缺失或越界引用会被替换为固定无法回答文本。

## 测试

```powershell
.\.venv\Scripts\python.exe -m pytest
```

测试使用 fake/mock 和 `tmp_path`，不访问真实 DeepSeek、Chroma runtime 数据或模型网络。
