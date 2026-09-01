# DeepSeek RAG 问答系统

一个可本地运行的增强版 RAG 项目：文档上传与解析、字符级切分、BGE dense embedding、ChromaDB 检索、CrossEncoder 重排、多轮问题改写、DeepSeek 答案生成、SQLite 会话、React 前端、安全日志、离线评估和 Docker Compose。

## 技术栈

- Python 3.11、FastAPI、Pydantic v2
- React、Vite、TypeScript
- DeepSeek OpenAI-compatible API
- `BAAI/bge-m3`、`BAAI/bge-reranker-v2-m3`
- ChromaDB、SQLite

DeepSeek 官方文档：<https://api-docs.deepseek.com/zh-cn/>

## 本地启动

后端（PowerShell）：

```powershell
Set-Location backend
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.lock.txt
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

`backend/requirements.txt` 是直接依赖声明；`backend/requirements.lock.txt` 是从干净 Python 3.11 解析出的部署与 CI 锁定文件。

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

状态严格表示最高有效阶段：`uploaded -> parsed -> chunked -> indexed`。Parse/Chunk 在内存计算成功后才替换旧产物；计算失败只写 `parse_error`/`chunk_error`，已有 parsed、chunks 和索引保持可用。成功重新 Parse 会让 chunks/index 失效，成功重新 Chunk 会让 index 失效。

## Embedding、检索与重排

`BAAI/bge-m3` 只生成 normalized dense vector，维度固定为 1024。Chroma collection 固定使用 cosine distance，并显式接收后端生成的 embedding，不使用 Chroma 默认 embedding function。

collection 固定为 `rag_chunks_v2`，metadata 固定为 schema v2、`BAAI/bge-m3`、1024 维、cosine；不匹配会返回 `CHROMA_COLLECTION_SCHEMA_MISMATCH`。项目不接受其他 embedding 模型配置。

索引替换采用 fail-closed：先生成并校验全部 embedding，再删除该文档旧向量、写入完整 chunk 集合并回读核对 ID。任一步失败都不会返回 indexed，文档状态回退为 `chunked` 并记录 `index_error`。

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

默认 `RAG_REQUIRE_VALID_CITATIONS=true`：非固定无法回答文本必须至少有一个合法引用，缺失、越界或混合非法引用会使答案被替换为固定无法回答文本，不会追加第二次 LLM 调用。Query condensation 和 RAG answer 固定使用 non-thinking；项目不再接受 thinking 环境配置。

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

只读 API（默认关闭）：

- `GET /api/logs/rag?limit=50&offset=0`
- `GET /api/logs/rag/{log_id}`

默认 `RAG_LOG_CONTENT_ENABLED=false`，日志只保存 log/conversation ID、候选与最终 chunk ID、distance、rerank score、token、latency、model、warning 和安全计数。`original_question`、`standalone_query`、`answer` 为 `null`，`final_source_previews` 为空数组，且 `content_logged=false`。

显式设置 `RAG_LOG_CONTENT_ENABLED=true` 才保存截断后的问题、改写 query、answer 和 source preview。仍不保存完整 prompt/context、embedding、API key、raw SDK response、traceback 或服务器绝对路径。

默认 `RAG_LOGS_API_ENABLED=false`，两个日志读取接口返回 404 `RAG_LOGS_API_DISABLED`。只在本机确有读取需求时显式开启。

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

评测样例必须包含 `answerable: bool`：可回答样例必须给出相关 chunk ID，不可回答样例必须为空。完成代表性标注后可运行阈值校准：

```powershell
.\backend\.venv\Scripts\python.exe evals\calibrate_thresholds.py `
  --results evals\eval_results.json `
  --output evals\threshold_calibration.json
```

工具以“至少一个最终来源通过”为预测，最大化 answerable/unanswerable macro-F1。少于 30 个可回答和 30 个不可回答样例时只输出分布及 `INSUFFICIENT_CALIBRATION_DATA`，不会推荐阈值；工具始终只输出建议，不修改 `.env`。当前示例集不足，因此 `RETRIEVAL_MAX_DISTANCE` 和 `RERANK_MIN_SCORE` 默认均未配置。

## Prompt Injection Scan

Indexing 阶段使用轻量关键词规则扫描 `chunk.text`，只写入布尔 metadata：

```text
possible_prompt_injection=true|false
```

默认 `RAG_ALLOW_UNSAFE_SOURCES=false`。命中或缺少扫描标记的候选仍保留在 dense retrieval diagnostics 中，但会在 rerank 和答案上下文前剔除，并返回对应 warning。全部来源被剔除时不调用 DeepSeek。

字段缺失表示“未扫描”，不表示安全。旧索引数据必须重新执行 index 才能获得扫描标记。系统不会返回命中的具体关键词。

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

Compose 的宿主机端口固定绑定 `127.0.0.1:8000` 与 `127.0.0.1:5173`，后端只运行一个 Uvicorn worker。该部署是本地单用户边界；若要监听局域网或公网，必须先增加共享 Bearer token 或由反向代理提供鉴权，不能只修改 bind 地址。

前端 bundle 只接收 `VITE_API_BASE_URL`，不包含 DeepSeek API key。该 URL 必须是浏览器可访问的地址，例如 `http://localhost:8000`，不能写容器内部地址 `http://backend:8000`。

`BACKEND_CORS_ORIGINS` 必须匹配浏览器实际打开前端的 origin，例如 `http://localhost:5173`。其值是逗号分隔字符串，不是 JSON list。

首次 embedding/reranker 请求仍可能下载模型。可在 `.env.docker` 设置 `HF_ENDPOINT`，HuggingFace cache volume 会避免每次容器重下。Python slim 若因平台缺少 wheel 而安装 torch 相关依赖失败，可补系统构建依赖或改用非 slim Python 镜像。

FastAPI 的上传大小检查不是网关限制；真实生产部署还需在 Nginx、API gateway 或负载均衡器设置上传上限。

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

## rag_chunks_v2 升级与回滚

本版本不会读取或删除旧 `rag_chunks` collection。升级前可保留 `data/chroma` 作为回滚副本，然后对每个已有文档重新执行 Parse、Chunk、Index，或在确认源文件完整后依次重新处理全部文档。只有新的 `rag_chunks_v2` 会参与检索；全部文档显示 `indexed` 且索引数量正确后再清理旧 collection。仓库不提供 v1 在线迁移或自动删除。

## 生产边界

当前只支持单机、单用户、单 FastAPI worker。未实现用户登录、权限和多用户隔离、streaming、Kubernetes、PostgreSQL/Redis、跨进程日志锁、日志轮转、集中监控 dashboard、OCR 或分布式向量数据库。这些能力应在明确需要时单独设计。
