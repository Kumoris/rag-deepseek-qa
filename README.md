# DeepSeek RAG 问答系统

一个可本地运行的增强版 RAG 项目：文档上传与解析、字符级切分、BGE dense embedding、ChromaDB 检索、CrossEncoder 重排、多轮问题改写、DeepSeek 答案生成、SQLite 会话、React 前端、安全日志、离线评估和 Docker Compose。

## 技术栈

- Python 3.10+、FastAPI、Pydantic v2
- React、Vite、TypeScript
- DeepSeek OpenAI-compatible API
- `BAAI/bge-m3`、`BAAI/bge-reranker-v2-m3`
- ChromaDB、SQLite

DeepSeek 官方文档：<https://api-docs.deepseek.com/zh-cn/>

## 本地启动

后端（PowerShell）：

```powershell
Set-Location backend
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

前端（另一个 PowerShell）：

```powershell
Set-Location frontend
corepack enable
pnpm install
pnpm run dev
```

前端默认打开 `http://localhost:5173`，后端为 `http://localhost:8000`。

## 配置与路径

实际 `.env` 放在项目根目录。后端通过 `find_project_root()` 定位项目根，不依赖启动命令的当前目录；没有 `.env` 时使用默认值。

```powershell
Copy-Item .env.example .env
```

所有相对数据路径以项目根目录解析：

```env
UPLOAD_DIR=./data/uploads
PARSED_DIR=./data/parsed
CHUNKS_DIR=./data/chunks
CHROMA_PERSIST_DIR=./data/chroma
CONVERSATION_DB_PATH=./data/conversations.sqlite3
RAG_LOGS_PATH=./data/logs/rag_logs.jsonl
```

运行数据不会写入 `backend/data`。`DEEPSEEK_API_KEY` 只供后端读取，不会通过 public config、前端 bundle、RAG logs 或错误响应返回。

## 数据处理 API

主要流程：

```text
upload -> parse -> chunk -> index -> retrieve -> rerank -> answer
```

主要接口：

- `POST /api/documents/upload`
- `GET /api/documents`
- `DELETE /api/documents/{document_id}`
- `POST /api/documents/{document_id}/parse`
- `POST /api/documents/{document_id}/chunk`
- `POST /api/documents/{document_id}/index`
- `GET /api/documents/indexed`
- `POST /api/retrieval/search`
- `POST /api/chat/rag`

支持 `.pdf`、`.txt`、`.md`、`.markdown`。PDF 使用文本层提取，不做 OCR；加密 PDF、复杂表格和扫描件不保证可用。

Chunking 使用 page 内字符窗口，默认 `CHUNK_SIZE=800`、`CHUNK_OVERLAP=120`，单位不是 token。Chunk ID 稳定为 `{document_id}_{chunk_index:06d}`。

## Embedding、检索与重排

`BAAI/bge-m3` 只生成 normalized dense vector，维度固定为 1024。Chroma collection 固定使用 cosine distance，并显式接收后端生成的 embedding，不使用 Chroma 默认 embedding function。

- `retrieval_distance`：越小越相似。
- `rerank_score`：CrossEncoder raw score，越大越相关。
- `use_rerank=false` 或 reranker 失败时回退到 dense top-k。

模型采用 lazy load。首次请求可能下载约 2GB 级模型并消耗较多内存。国内网络可设置：

```powershell
$env:HF_ENDPOINT = "https://hf-mirror.com"
```

## Query Condensation 与 RAG

多轮问题可先改写为独立检索 query：

```text
original question + history -> standalone_query -> retrieval
```

`changed/query_was_rewritten` 只是清洗后字符串比较，不是语义等价判断。History 仅用于 query condensation，不进入最终答案 context，也不是引用来源。

首轮问题没有 history 时会直接使用原问题检索，这是正常状态；RAG API 不向用户返回 `QUERY_CONDENSE_NO_HISTORY`。

RAG 请求示例：

```powershell
$body = @{
  question = "它有什么优点？"
  history = @(
    @{ role = "user"; content = "RAG 是什么？" },
    @{ role = "assistant"; content = "RAG 是检索增强生成。" }
  )
  retrieval_top_n = 20
  rerank_top_k = 5
  use_rerank = $true
  use_query_condense = $true
} | ConvertTo-Json -Depth 5

Invoke-RestMethod -Uri "http://127.0.0.1:8000/api/chat/rag" -Method Post -ContentType "application/json; charset=utf-8" -Body $body
```

回答只允许引用 final sources，引用格式为 `[1]`、`[2]`。没有可用来源时不调用 DeepSeek，返回“根据已提供资料无法确定”。

## 会话持久化

`POST /api/conversations` 创建会话。向 `/api/chat/rag` 传入 `conversation_id` 时，后端从 SQLite 读取最近历史并原子保存本轮 user/assistant 消息；此时不能同时传非空 request history。

不传 `conversation_id` 时是 stateless 模式，不写 SQLite。SQLite 适合本地或单机轻量并发，不是高并发生产数据库。

## 前端页面

Step 14 前端包含：首页、文档、文档处理、RAG 问答、会话历史和公开配置。前端只连接 FastAPI，不直接调用 DeepSeek、ChromaDB 或 embedding 模型，也不在浏览器存储完整会话。

所有后端文本通过 React 文本节点展示，不使用 HTML 注入。

## 安全 RAG Logs

成功的 `/api/chat/rag` 响应会写入：

```text
data/logs/rag_logs.jsonl
```

只读 API：

- `GET /api/logs/rag?limit=50&offset=0`
- `GET /api/logs/rag/{log_id}`

日志保存 query、候选/重排 ID 与分数、截断后的 answer/source preview、token usage、warnings 和安全标记计数。不保存完整 prompt、完整 context、embedding、API key、raw SDK response、traceback 或服务器绝对路径。

`final_source_ids`、`final_chunk_ids`、`final_source_previews` 按顺序对齐；preview 使用 `RAG_LOGS_MAX_SOURCE_PREVIEW_CHARS` 截断。

日志在 SQLite 会话 transaction 成功后独立写入。写入失败不会回滚会话或让 RAG 请求失败，只向当前响应追加 `RAG_LOG_WRITE_FAILED`；该 warning 不会被二次写入失败的同一条日志。

JSONL 使用 `threading.Lock`，只保证单进程 append。多进程生产部署应改用集中日志系统或数据库。

## Offline Evaluation

`evals/eval_dataset.json` 是小样例，实际使用前应按已索引语料调整相关 chunk IDs。

```powershell
.\backend\.venv\Scripts\python.exe evals\run_eval.py `
  --api-base-url http://localhost:8000 `
  --dataset evals\eval_dataset.json `
  --output evals\eval_results.json
```

默认比较 rerank on/off 与 query condensation on/off 四种组合。脚本只调用 HTTP API，不直接调用 DeepSeek SDK、内部 service、ChromaDB 或 embedding。

Before-rerank 指标会先调用 `/api/chat/rag`，再严格使用其返回的 `standalone_query` 调用 `/api/retrieval/search`，不会重新 condensation，也不会使用 original question。

输出包含 query rewrite、before/after retrieval、rerank improvement、answer keyword、latency 和 token 指标。空期望或缺失值记为 `null`，聚合 rate 时跳过。

## Prompt Injection Scan

Indexing 阶段使用轻量关键词规则扫描 `chunk.text`，只写入布尔 metadata：

```text
possible_prompt_injection=true|false
```

命中不会删除 chunk、阻断 retrieval 或阻断 answer。Final sources 中存在风险标记时返回 `RAG_SOURCE_POSSIBLE_PROMPT_INJECTION`；字段缺失或不是 boolean 时返回 `RAG_SOURCE_PROMPT_INJECTION_SCAN_MISSING`。

字段缺失表示“未扫描”，不表示安全。Step 15C 之前已索引的数据必须重新执行 index 才能获得扫描标记。系统不会返回命中的具体关键词。

## Docker Compose

PowerShell：

```powershell
Copy-Item .env.docker.example .env.docker
# 编辑 .env.docker，填写 DEEPSEEK_API_KEY
docker compose --env-file .env.docker up --build
```

POSIX shell：

```sh
cp .env.docker.example .env.docker
# edit DEEPSEEK_API_KEY
docker compose --env-file .env.docker up --build
```

Compose 使用：

- `rag_data:/app/data` 保存 uploads、parsed、chunks、Chroma、SQLite 和 logs。
- `hf_cache:/root/.cache/huggingface` 保存模型缓存。

前端 bundle 只接收 `VITE_API_BASE_URL`，不包含 DeepSeek API key。该 URL 必须是浏览器可访问的地址，例如 `http://localhost:8000`，不能写容器内部地址 `http://backend:8000`。

`BACKEND_CORS_ORIGINS` 必须匹配浏览器实际打开前端的 origin，例如 `http://localhost:5173`。其值是逗号分隔字符串，不是 JSON list。

首次 embedding/reranker 请求仍可能下载模型。可在 `.env.docker` 设置 `HF_ENDPOINT`，HuggingFace cache volume 会避免每次容器重下。Python slim 若因平台缺少 wheel 而安装 torch 相关依赖失败，可补系统构建依赖或改用非 slim Python 镜像。

FastAPI 的上传大小检查不是网关限制；真实生产部署还需在 Nginx、API gateway 或负载均衡器设置上传上限。

## PDF-Extract-Kit 视觉解析

默认 PDF 解析仍使用 `pypdf`。如需用 PDF-Extract-Kit 处理扫描件、公式或视觉版式丰富的 PDF，先单独安装并下载 PDF-Extract-Kit 模型，然后配置：

```env
PDF_PARSE_BACKEND=visual
VISUAL_PDF_PYTHON=python
VISUAL_PDF_EXTRACT_KIT_DIR=C:\path\to\PDF-Extract-Kit
VISUAL_PDF_TIMEOUT_SECONDS=900
```

`PDF_PARSE_BACKEND=auto` 只在 `VISUAL_PDF_EXTRACT_KIT_DIR` 配置完整时使用视觉解析，否则回退 `pypdf`。PDF-Extract-Kit 依赖较重，默认不塞进后端镜像；需要容器内运行时，应把工具目录和模型权重挂载进 backend 容器。

对比实验：

```powershell
.\backend\.venv\Scripts\python.exe evals\run_pdf_parse_backend_eval.py `
  --dataset evals\pdf_parse_backend_dataset.json `
  --visual-pdf-extract-kit-dir C:\path\to\PDF-Extract-Kit
```

把样本 PDF 放到 `evals/samples/` 并更新 dataset 里的期望关键词。输出写入 `evals/results/pdf_parse_backend_pypdf.json`、`evals/results/pdf_parse_backend_visual.json` 和 `evals/results/pdf_parse_backend_comparison.md`。

## 测试

后端：

```powershell
Set-Location backend
.\.venv\Scripts\python.exe -m pytest
```

前端：

```powershell
Set-Location frontend
pnpm run typecheck
pnpm run lint
pnpm run build
```

默认测试不会真实调用 DeepSeek、下载/加载模型、构建 Docker 镜像或写入真实运行数据。

## 生产边界

当前未实现用户登录、权限和多用户隔离、streaming、Kubernetes、PostgreSQL/Redis、跨进程日志锁、日志轮转、集中监控 dashboard、OCR 或分布式向量数据库。这些能力应在明确需要时单独设计。
