# PDF-Extract-Kit 融合方案

> 目标：把 PDF-Extract-Kit 的视觉型 PDF 解析能力接入现有 RAG 知识问答系统，提高表格、公式、图表、扫描件和复杂版式 PDF 的数据处理质量，同时尽量不改变现有 RAG 主流程。

## 1. 背景

现有 RAG 系统的主流程是：

```text
上传文档 -> 解析文档 -> 文本分块 -> BGE-M3 embedding -> Chroma 索引 -> 检索 -> rerank -> DeepSeek 回答
```

原始 PDF 解析主要依赖 `pypdf`。它对普通文本型 PDF 速度快、成本低，但对以下内容不稳定：

- 扫描件或图片型 PDF
- 多栏排版、复杂版式
- 表格结构
- 公式
- 图表中的文字或结构化内容

PDF-Extract-Kit 可以补足这部分能力。它提供：

- 版面检测：DocLayout-YOLO
- 公式检测：YOLO
- 公式识别：UniMERNet，输出 LaTeX
- OCR：PaddleOCR
- 表格识别：StructEqTable，输出 Markdown 表格

本方案不迁移 PDF-Extract-Kit 的完整应用，也不替换现有 RAG 架构，只把它作为一个 PDF 解析后端接入现有 `parse` 阶段。

## 2. 总体结论

PDF-Extract-Kit 的最佳接入点是：

```text
POST /api/documents/{document_id}/parse
```

也就是 **PDF -> ParsedDocument** 这一步。

接入后，整体流程变成：

```text
上传 PDF
  -> parse 阶段选择解析后端
      -> pypdf：普通文本抽取
      -> visual：PDF-Extract-Kit 转 Markdown/JSON
  -> 保存 ParsedDocument
  -> chunk
  -> index
  -> retrieve/rerank
  -> DeepSeek RAG answer
```

核心原则：

- 不新增公开业务 API
- 不改前端上传、分块、索引、问答流程
- 不改 BGE-M3、Chroma、reranker、DeepSeek
- 只在 PDF 解析阶段增加一个可选后端
- 默认仍然使用 `pypdf`
- 对表格、公式、扫描件、复杂版式 PDF 手动启用 `visual`

## 3. 为什么接在 parse 阶段

RAG 的准确度很大程度取决于进入索引的文本质量。如果 PDF 解析阶段丢掉表格、公式或图表文字，后面的 embedding、rerank、LLM 都无法凭空恢复。

把 PDF-Extract-Kit 接在 parse 阶段有几个好处：

1. 影响面最小  
   只改 PDF 解析，不改后续 RAG 管线。

2. 与现有数据模型兼容  
   PDF-Extract-Kit 输出最终会被转换成系统已有的 `ParsedDocument`。

3. 便于 A/B 实验  
   同一份 PDF 可以分别用 `pypdf` 和 `visual` 解析，然后进入相同的 chunk/index/RAG 流程。

4. 易于回退  
   如果 visual 解析失败或成本过高，可以回退 `pypdf`。

## 4. 当前代码中的接入点

### 4.1 配置入口

文件：

```text
backend/app/core/config.py
```

当前新增配置：

```python
pdf_parse_backend: Literal["pypdf", "visual", "auto"] = "pypdf"
visual_pdf_python: str = "python"
visual_pdf_extract_kit_dir: str = ""
visual_pdf_timeout_seconds: int = 900
```

含义：

| 配置项 | 说明 |
|---|---|
| `PDF_PARSE_BACKEND=pypdf` | 默认模式，使用 pypdf |
| `PDF_PARSE_BACKEND=visual` | 强制使用 PDF-Extract-Kit |
| `PDF_PARSE_BACKEND=auto` | 配置完整时使用 visual，否则回退 pypdf |
| `VISUAL_PDF_PYTHON` | 用来运行 PDF-Extract-Kit 的 Python 解释器 |
| `VISUAL_PDF_EXTRACT_KIT_DIR` | PDF-Extract-Kit 项目目录 |
| `VISUAL_PDF_TIMEOUT_SECONDS` | visual 解析超时时间 |

推荐本地配置示例：

```env
PDF_PARSE_BACKEND=visual
VISUAL_PDF_PYTHON=C:/path/to/rag-deepseek-qa/backend/.venv/Scripts/python.exe
VISUAL_PDF_EXTRACT_KIT_DIR=../PDF-Extract-Kit
VISUAL_PDF_TIMEOUT_SECONDS=3600
```

### 4.2 API 入口

文件：

```text
backend/app/api/routes_parse.py
```

接口：

```http
POST /api/documents/{document_id}/parse
```

核心调用：

```python
parsed = parse_document_file(document_metadata=document, settings=settings)
parsed_store.save_parsed_document(parsed)
```

这里没有区分 `pypdf` 或 `visual`，具体分流交给 `parse_document_file()`。

### 4.3 解析后端分流

文件：

```text
backend/app/services/document_parser.py
```

关键逻辑：

```python
if document_metadata.file_ext == ".pdf":
    parser = _resolve_pdf_parser(settings)
    pages = (
        parse_visual_pdf_file(safe_path, settings=settings)
        if parser == VISUAL_PARSER_NAME
        else parse_pdf_file(safe_path)
    )
```

也就是说：

- 如果 `PDF_PARSE_BACKEND=pypdf`，调用 `parse_pdf_file()`
- 如果 `PDF_PARSE_BACKEND=visual`，调用 `parse_visual_pdf_file()`
- 如果 `PDF_PARSE_BACKEND=auto`，并且 visual 配置完整，则调用 visual，否则回退 pypdf

### 4.4 PDF-Extract-Kit 调用方式

当前实现没有把 PDF-Extract-Kit 作为 Python 包直接 import，而是通过子进程调用：

```python
subprocess.run(
    [
        settings.visual_pdf_python,
        str(script),
        "--config",
        str(config_path),
    ],
    cwd=kit_dir,
    env=_visual_pdf_env(kit_dir),
    capture_output=True,
    text=True,
    timeout=settings.visual_pdf_timeout_seconds,
    check=False,
)
```

实际调用的脚本是：

```text
PDF-Extract-Kit/project/pdf2markdown/scripts/run_project.py
```

这种方式的优点：

- 依赖隔离简单
- 不需要深度改造 PDF-Extract-Kit
- 调用失败可以明确捕获
- 对现有 RAG 代码侵入最小

代价：

- 每次解析是一个较重的外部推理任务
- 解析耗时明显高于 pypdf
- stdout/stderr 只有子进程结束后才完整返回

## 5. visual 解析的内部流程

当前 `parse_visual_pdf_file()` 的流程如下：

```text
1. 检查 PDF-Extract-Kit 目录和 run_project.py 是否存在
2. 创建临时目录
3. 把上传的 PDF 复制到临时 input 目录
4. 动态生成 pdf2markdown.yaml
5. 调用 PDF-Extract-Kit 的 run_project.py
6. 等待输出 JSON 或 Markdown
7. 把输出转换成 ParsedPage
8. 返回 ParsedDocument
```

伪代码：

```python
def parse_visual_pdf_file(file_path, settings):
    kit_dir, script = _visual_pdf_paths(settings)

    with TemporaryDirectory() as tmp:
        input_dir = tmp / "input"
        output_dir = tmp / "output"
        copy_pdf(file_path, input_dir)

        config_path = tmp / "pdf2markdown.yaml"
        write_config(config_path, input_dir, output_dir)

        run([
            settings.visual_pdf_python,
            script,
            "--config",
            config_path,
        ])

        if output_json_exists:
            return _visual_pages_from_json(json_path)
        if output_md_exists:
            return _visual_pages_from_markdown(md_path)
```

## 6. PDF-Extract-Kit 配置内容

当前动态生成的配置包含以下任务：

```python
"tasks": {
    "layout_detection": {...},
    "formula_detection": {...},
    "formula_recognition": {...},
    "ocr": {...},
    "table_parsing": {...},
}
```

### 6.1 版面检测

```python
"layout_detection": {
    "model": "layout_detection_yolo",
    "model_config": {
        "img_size": 1024,
        "conf_thres": 0.25,
        "iou_thres": 0.45,
        "model_path": "pdf_extract_kit/models/Layout/YOLO/doclayout_yolo_ft.pt"
    }
}
```

用途：

- 检测标题、正文、表格、图片、公式等版面块
- 决定后续 OCR、公式识别、表格识别的区域

### 6.2 公式检测

```python
"formula_detection": {
    "model": "formula_detection_yolo",
    "model_config": {
        "img_size": 1280,
        "conf_thres": 0.25,
        "iou_thres": 0.45,
        "model_path": "pdf_extract_kit/models/MFD/YOLO/yolo_v8_ft.pt"
    }
}
```

用途：

- 找到页面中的公式区域
- 为公式识别模型提供输入

### 6.3 公式识别

```python
"formula_recognition": {
    "model": "formula_recognition_unimernet",
    "model_config": {
        "cfg_path": "pdf_extract_kit/configs/unimernet.yaml",
        "model_path": "pdf_extract_kit/models/MFR/unimernet_tiny"
    }
}
```

用途：

- 将公式图片识别成 LaTeX
- 让公式可以进入文本检索和 RAG 上下文

### 6.4 OCR

```python
"ocr": {
    "model": "ocr_ppocr",
    "model_config": {
        "lang": "ch",
        "det_model_dir": "pdf_extract_kit/models/OCR/PaddleOCR/det/ch_PP-OCRv4_det",
        "rec_model_dir": "pdf_extract_kit/models/OCR/PaddleOCR/rec/ch_PP-OCRv4_rec"
    }
}
```

用途：

- 识别扫描件、截图、图表里的中文文字
- 对图片型 PDF 特别关键

### 6.5 表格识别

```python
"table_parsing": {
    "model": "table_parsing_struct_eqtable",
    "model_config": {
        "model_path": "pdf_extract_kit/models/TabRec/StructEqTable",
        "output_format": "markdown"
    }
}
```

用途：

- 把表格结构转换成 Markdown 表格
- 保留行列关系
- 改善表格问答准确度

## 7. 输出如何进入现有 RAG

PDF-Extract-Kit 输出后，系统会转换成统一的内部结构：

```python
ParsedDocument(
    document_id=...,
    parser="visual_pdf_extract_kit",
    pages=[
        ParsedPage(page_number=1, text="...", char_count=...),
        ...
    ]
)
```

这一步很关键：后续所有模块只认识 `ParsedDocument`，不需要知道文本来自 pypdf 还是 PDF-Extract-Kit。

### 7.1 JSON 转 Markdown

当前 JSON 转文本逻辑：

```python
for block in sorted(blocks, key=_block_order):
    category = block["category_type"]
    text = block.get("text")
    latex = block.get("latex")

    if category == "title":
        lines.append(f"# {text}")
    elif category in {"table", "plain text", "text", ...}:
        lines.append(text)
    elif category in {"inline", "isolated", "isolate_formula"}:
        lines.append(latex or text)
```

排序逻辑：

```python
return int(float(poly[1]) * 3000 + float(poly[0]))
```

即先按页面纵坐标排序，再按横坐标排序。

## 8. 分块阶段如何适配

文件：

```text
backend/app/services/chunking_service.py
```

普通 pypdf 文本使用字符窗口切分：

```python
split_text_into_chunks()
```

visual Markdown 使用 Markdown 分块：

```python
split_markdown_into_chunks()
```

选择逻辑：

```python
splitter = (
    split_markdown_into_chunks
    if parsed_document.parser == "visual_pdf_extract_kit"
    else split_text_into_chunks
)
```

原因：

- visual 输出更接近 Markdown
- 标题、段落、公式、表格应该尽量保留在同一个上下文块里
- 避免把 Markdown 表格和公式切碎

## 9. 完整数据流

```mermaid
flowchart TD
    A["用户上传 PDF"] --> B["保存到 UPLOAD_DIR"]
    B --> C["POST /api/documents/{id}/parse"]
    C --> D{"PDF_PARSE_BACKEND"}
    D -->|"pypdf"| E["pypdf extract_text"]
    D -->|"visual"| F["PDF-Extract-Kit run_project.py"]
    D -->|"auto"| G{"visual 配置完整?"}
    G -->|"是"| F
    G -->|"否"| E
    F --> H["layout / formula / OCR / table"]
    H --> I["输出 JSON / Markdown"]
    E --> J["ParsedDocument"]
    I --> J
    J --> K["保存 PARSED_DIR"]
    K --> L["POST /chunk"]
    L --> M{"parser == visual_pdf_extract_kit"}
    M -->|"是"| N["Markdown 分块"]
    M -->|"否"| O["字符窗口分块"]
    N --> P["保存 CHUNKS_DIR"]
    O --> P
    P --> Q["POST /index"]
    Q --> R["BGE-M3 embedding"]
    R --> S["Chroma"]
    S --> T["retrieval + rerank"]
    T --> U["DeepSeek RAG answer"]
```

## 10. A/B 实验结果

我们用 `sample/ch10 智能问答.pdf` 跑过完整 A/B：

```text
pypdf  -> parse -> chunk -> index -> RAG
visual -> parse -> chunk -> index -> RAG
```

核心结果：

| 指标 | pypdf | PDF-Extract-Kit |
|---|---:|---:|
| parse latency | 约 5.5 秒 | 约 968.8 秒 |
| chunk_count | 90 | 59 |
| answer keyword hit rate | 0.625 | 0.750 |
| average answer coverage | 0.719 | 0.844 |
| unable answer rate | 0.250 | 0.125 |

结论：

- 普通正文类问题，两者差距不大
- 表格、公式、图表类问题，visual 明显更强
- visual 成本很高，不适合作为所有 PDF 的默认解析方式

## 11. visual 优势案例

### 11.1 表格行内容

问题：

```text
表10.1中，事实类问题的示例问题和答案分别是什么？
```

pypdf 表现：

```text
根据已提供资料无法确定
```

visual 表现：

```text
复旦大学成立于那年？ / 1905年
```

原因：

- pypdf 没有稳定抽取表10.1的结构化行内容
- PDF-Extract-Kit 能将表格识别成 Markdown 表格

### 11.2 图表中的表格列名

问题：

```text
表格问答样例的奥运会表格中列名有哪些？
```

pypdf 表现：

```text
根据已提供资料无法确定
```

visual 表现：

```text
Year、City、Country、Nations
```

原因：

- visual 能识别图表区域中的表格结构
- pypdf 只抽到了附近正文，没有保留表格列结构

### 11.3 公式识别

问题：

```text
BM25如何计算两个问题Q1和Q2的相似度？请列出核心公式。
```

pypdf 表现：

```text
只知道 BM25 用于相似度计算，但无法给出具体公式。
```

visual 表现：

```text
f_BM25(Q1, Q2)
freq(Q1_i, Q2)
IDF(Q1_i)
BM25(Q1, Q2) = (f_BM25(Q1,Q2) + f_BM25(Q2,Q1)) / 2
```

原因：

- pypdf 对公式抽取不完整
- visual 通过公式识别模型将公式转成 LaTeX-like 文本

### 11.4 模型结构公式

问题：

```text
CLTR模型中，行列交互模型如何计算行和列包含答案的概率？请写出相关公式。
```

pypdf 表现：

```text
只能描述“输入 BERT + 二分类器”，无法确定精确公式。
```

visual 表现：

```text
H_{r_i} = BERT(q, r_i)
H_{c_j} = BERT(q, c_j)
P_{r_i} = Binary Classifier(H_{r_i})
P_{c_j} = Binary Classifier(H_{c_j})
```

原因：

- visual 保留了公式块
- 检索上下文中有可直接引用的数学表达式

## 12. 推荐使用策略

### 12.1 默认策略

默认继续使用：

```env
PDF_PARSE_BACKEND=pypdf
```

适合：

- 普通文本 PDF
- 文档量大
- 对解析速度敏感
- 不需要表格/公式精确问答

### 12.2 手动开启 visual

对以下文档使用：

```env
PDF_PARSE_BACKEND=visual
```

适合：

- 扫描件
- 表格密集 PDF
- 公式密集 PDF
- 图表多的课件、论文、财报
- 需要高质量 Markdown 的批处理任务

### 12.3 auto 模式

可以用于较温和的自动化：

```env
PDF_PARSE_BACKEND=auto
```

当前逻辑：

- 如果 visual 配置完整，走 visual
- 否则回退 pypdf

后续可以增强成：

- 普通 PDF 默认 pypdf
- 检测到扫描页、表格密集、公式密集时自动 visual

## 13. 错误处理

当前 visual 解析失败会返回明确错误码：

| 错误码 | 含义 |
|---|---|
| `VISUAL_PARSER_NOT_CONFIGURED` | PDF-Extract-Kit 路径或脚本不存在 |
| `VISUAL_PARSER_TIMEOUT` | 超时 |
| `VISUAL_PARSER_FAILED` | 子进程非零退出 |
| `VISUAL_PARSER_OUTPUT_MISSING` | 没有生成 JSON/Markdown |
| `VISUAL_PARSER_OUTPUT_INVALID` | 输出 JSON 格式不对 |
| `PARSED_TEXT_EMPTY` | 最终文本为空 |

这些错误不会泄露本机模型路径、命令行细节或密钥。

## 14. 部署注意事项

### 14.1 模型文件

需要保证以下模型目录存在：

```text
PDF-Extract-Kit/pdf_extract_kit/models
```

关键模型包括：

```text
Layout/YOLO/doclayout_yolo_ft.pt
MFD/YOLO/yolo_v8_ft.pt
MFR/unimernet_tiny
OCR/PaddleOCR/det/ch_PP-OCRv4_det
OCR/PaddleOCR/rec/ch_PP-OCRv4_rec
TabRec/StructEqTable
```

### 14.2 Python 环境

`VISUAL_PDF_PYTHON` 必须能运行：

```text
PDF-Extract-Kit/project/pdf2markdown/scripts/run_project.py
```

如果后端 `.venv` 已经安装好 PDF-Extract-Kit 所需依赖，可以直接使用后端 `.venv`。

如果使用 Conda，需要配置：

```env
VISUAL_PDF_PYTHON=C:/path/to/conda/envs/pdf-extract-kit-1.0/python.exe
```

但实际运行前要确认该环境能正常 import PDF-Extract-Kit、torch、ultralytics、paddleocr 等依赖。

### 14.3 超时

全量视觉解析成本很高。以 `ch10 智能问答.pdf` 为例：

```text
pypdf: 约 5.5 秒
visual: 约 16 分钟
```

建议：

```env
VISUAL_PDF_TIMEOUT_SECONDS=3600
```

## 15. 当前已知问题

### 15.1 visual 解析成本高

原因：

- 需要跑 layout detection
- 需要跑 OCR
- 需要跑公式检测/识别
- 需要跑表格识别

建议：

- 默认不启用 visual
- 对高价值文档使用 visual
- 放到批处理任务或后台任务中执行

### 15.2 表格后半部分可能截断

实验中 `table_howto` 问题两边都失败，说明表10.1后半截没有稳定进入当前 ParsedDocument。

可能原因：

- 当前适配器优先读取 JSON，然后自己拼 Markdown
- JSON 中部分 layout block 可能没有完整 table text
- PDF-Extract-Kit 合并后的 `.md` 可能比 JSON 重建结果更完整

建议优化：

```text
如果 .md 存在，优先使用 PDF-Extract-Kit 生成的 Markdown；
如果 .md 不存在，再从 JSON 重建 Markdown。
```

更进一步：

```text
JSON 用来保留 page_number；
Markdown 用来保留表格/公式质量；
两者合并生成 ParsedDocument。
```

### 15.3 目前没有任务队列

visual 解析很慢，如果放在线上接口同步执行，用户会等待很久。

当前为了最小改动，仍然沿用同步 parse。

后续如果要产品化，建议新增：

- 后台任务队列
- 解析进度
- 可取消任务
- 解析结果缓存

## 16. 后续优化路线

按优先级建议如下：

### P0：保留当前最小可用接入

目标：

- 保持 `PDF_PARSE_BACKEND=pypdf` 默认
- `visual` 作为手动选项
- 继续使用当前 API 和 RAG 流程

这是当前已经完成的融合方式。

### P1：优先使用 PDF-Extract-Kit 的 Markdown 输出

当前问题：

```text
JSON -> 自己拼 Markdown，可能丢表格后半部分
```

建议：

```text
优先读取 .md；
再读取 .json；
必要时合并两者。
```

收益：

- 表格保真度更高
- 公式和段落顺序更接近 PDF-Extract-Kit 原生输出
- 减少适配器自己排序带来的错误

### P2：增加文档级解析策略

可以增加轻量判断：

```text
文本层可抽取字符数很少 -> visual
页面图片比例高 -> visual
文件名或用户手动选择 visual -> visual
普通文本 PDF -> pypdf
```

目标：

- 不让所有 PDF 都走 visual
- 对真正需要视觉解析的 PDF 自动提质

### P3：后台任务化

当 visual 用于生产场景时，应避免同步阻塞 HTTP 请求。

建议：

```text
POST /parse -> 创建任务
GET /parse/tasks/{task_id} -> 查询进度
```

当前可以先不做，因为最小融合方案已经能完成验证。

### P4：多模态检索

当前方案仍然是：

```text
PDF -> Markdown text -> text embedding
```

后续如果需要图像级问答，可以考虑：

- 保存图表截图
- 对图片生成 caption
- 建立图片向量索引
- answer 时同时引用文本和图片

这不是当前阶段必须做的。

## 17. 如何复现实验

完整 A/B 脚本：

```text
evals/run_ch10_full_rag_ab.py
```

公式/图表追加实验：

```text
evals/run_ch10_formula_chart_queries_ab.py
```

结果目录：

```text
evals/results/ch10_full_rag_ab
```

关键报告：

```text
evals/results/ch10_full_rag_ab/ch10_full_rag_comparison.md
evals/results/ch10_full_rag_ab/ch10_formula_chart_queries.md
evals/results/ch10_full_rag_ab/ch10_extra_queries.md
```

实验逻辑：

```text
1. 启动一套隔离 pypdf 后端
2. 上传同一份 PDF
3. parse/chunk/index
4. 对同一组问题跑 RAG
5. 关闭 pypdf 后端
6. 启动一套隔离 visual 后端
7. 重复同样流程
8. 输出 JSON 和 Markdown 对比报告
```

隔离目录包括：

```text
UPLOAD_DIR
PARSED_DIR
CHUNKS_DIR
CHROMA_PERSIST_DIR
DOCUMENTS_METADATA_PATH
CONVERSATION_DB_PATH
RAG_LOGS_PATH
```

这样可以避免两组实验互相污染。

## 18. 给接手开发者的实现摘要

如果要理解或继续开发，只需要看这几处：

| 模块 | 文件 | 作用 |
|---|---|---|
| 配置 | `backend/app/core/config.py` | 定义 `PDF_PARSE_BACKEND` 和 visual 配置 |
| parse API | `backend/app/api/routes_parse.py` | 接收 `/parse` 请求 |
| 解析适配器 | `backend/app/services/document_parser.py` | pypdf / visual 分流，调用 PDF-Extract-Kit |
| 分块 | `backend/app/services/chunking_service.py` | visual 输出按 Markdown 分块 |
| 实验 | `evals/run_ch10_full_rag_ab.py` | 完整 A/B |
| 公式图表实验 | `evals/run_ch10_formula_chart_queries_ab.py` | 公式/图表差异问题 |

最重要的函数：

```python
parse_document_file()
parse_visual_pdf_file()
_visual_pdf_config()
_visual_pages_from_json()
_page_markdown()
chunk_parsed_document()
```

## 19. 最终推荐方案

生产默认：

```env
PDF_PARSE_BACKEND=pypdf
```

高质量解析场景：

```env
PDF_PARSE_BACKEND=visual
```

推荐落地策略：

1. 默认 pypdf，保证速度和稳定性。
2. 对表格、公式、扫描件、复杂版式 PDF 使用 visual。
3. visual 结果仍然写入现有 `ParsedDocument`。
4. 后续 chunk/index/retrieve/rerank/RAG 不改。
5. 用 A/B 实验判断某类文档是否值得开启 visual。

一句话总结：

```text
PDF-Extract-Kit 不替换 RAG 系统，只作为 parse 阶段的高质量 PDF -> Markdown 解析后端；它用更高解析成本换来表格、公式、图表类问题的显著准确率提升。
```
