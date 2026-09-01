import { useCallback, useEffect, useState } from "react"
import { Braces, DatabaseZap, RefreshCw, Scissors } from "lucide-react"
import {
  chunkDocument,
  indexDocument,
  listDocuments,
  parseDocument,
  toApiError,
} from "../api/client"
import type {
  ApiError,
  ChunkDocumentResponse,
  DocumentRecord,
  IndexDocumentResponse,
  ParseDocumentResponse,
} from "../api/types"
import {
  ErrorBanner,
  LoadingButton,
  PageHeader,
  StatusBadge,
} from "../components/ui"

type Operation = "parse" | "chunk" | "index"
type OperationResult = ParseDocumentResponse | ChunkDocumentResponse | IndexDocumentResponse

export function ProcessingPage() {
  const [documents, setDocuments] = useState<DocumentRecord[]>([])
  const [selectedId, setSelectedId] = useState("")
  const [activeOperation, setActiveOperation] = useState<Operation | null>(null)
  const [result, setResult] = useState<OperationResult | null>(null)
  const [error, setError] = useState<ApiError | null>(null)
  const [loading, setLoading] = useState(true)

  const refresh = useCallback(async () => {
    setLoading(true)
    try {
      const response = await listDocuments()
      setDocuments(response.documents)
      setSelectedId((current) => current || response.documents[0]?.document_id || "")
      setError(null)
    } catch (caught) {
      setError(toApiError(caught, "文档列表加载失败。"))
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    void refresh()
  }, [refresh])

  async function run(operation: Operation) {
    if (!selectedId) return
    const invalidatesDownstream =
      (operation === "parse" && selected?.status !== "uploaded")
      || (operation === "chunk" && ["chunked", "indexed"].includes(selected?.status || ""))
    if (
      invalidatesDownstream
      && !window.confirm("重新处理会使现有下游切分或索引失效，确认继续？")
    ) return
    setActiveOperation(operation)
    try {
      const response = operation === "parse"
        ? await parseDocument(selectedId)
        : operation === "chunk"
          ? await chunkDocument(selectedId)
          : await indexDocument(selectedId)
      setResult(response)
      setError(null)
      await refresh()
    } catch (caught) {
      setError(toApiError(caught, `${operation} 操作失败。`))
    } finally {
      setActiveOperation(null)
    }
  }

  const selected = documents.find((document) => document.document_id === selectedId)
  const canChunk = selected ? ["parsed", "chunked", "indexed"].includes(selected.status) : false
  const canIndex = selected ? ["chunked", "indexed"].includes(selected.status) : false

  return (
    <>
      <PageHeader
        title="文档处理"
        description="按 parse、chunk、index 顺序处理文档。"
        actions={
          <LoadingButton className="secondary-button" loading={loading} onClick={() => void refresh()} type="button">
            <RefreshCw size={17} /> 刷新
          </LoadingButton>
        }
      />
      <ErrorBanner error={error} />

      <section className="content-section">
        <div className="field-group">
          <label htmlFor="processing-document">选择文档</label>
          <select id="processing-document" onChange={(event) => { setSelectedId(event.target.value); setResult(null) }} value={selectedId}>
            <option value="">请选择</option>
            {documents.map((document) => (
              <option key={document.document_id} value={document.document_id}>
                {document.original_filename} · {document.status}
              </option>
            ))}
          </select>
        </div>

        {selected ? (
          <div className="selected-document">
            <div>
              <strong>{selected.original_filename}</strong>
              <span>{selected.document_id}</span>
            </div>
            <StatusBadge value={selected.status} />
          </div>
        ) : null}

        <div className="processing-actions">
          <LoadingButton className="secondary-button" disabled={!selectedId || activeOperation !== null} loading={activeOperation === "parse"} onClick={() => void run("parse")} type="button">
            <Braces size={17} /> Parse
          </LoadingButton>
          <LoadingButton className="secondary-button" disabled={!canChunk || activeOperation !== null} loading={activeOperation === "chunk"} onClick={() => void run("chunk")} type="button">
            <Scissors size={17} /> Chunk
          </LoadingButton>
          <LoadingButton className="primary-button" disabled={!canIndex || activeOperation !== null} loading={activeOperation === "index"} onClick={() => void run("index")} type="button">
            <DatabaseZap size={17} /> Index
          </LoadingButton>
        </div>
      </section>

      <section className="content-section">
        <div className="section-heading"><h2>处理结果</h2></div>
        {result ? (
          <dl className="config-table">
            <div><dt>状态</dt><dd>{result.status}</dd></div>
            {"parsed_file" in result ? <div><dt>Parsed JSON</dt><dd>{result.parsed_file}</dd></div> : null}
            {"page_count" in result ? <div><dt>页数</dt><dd>{result.page_count}</dd></div> : null}
            {"chunk_file" in result ? <div><dt>Chunk JSON</dt><dd>{result.chunk_file}</dd></div> : null}
            {"chunk_count" in result ? <div><dt>Chunk 数量</dt><dd>{result.chunk_count}</dd></div> : null}
            {"indexed_chunk_count" in result ? <div><dt>索引数量</dt><dd>{result.indexed_chunk_count}</dd></div> : null}
            {"embedding_model" in result ? <div><dt>Embedding</dt><dd>{result.embedding_model}</dd></div> : null}
          </dl>
        ) : <div className="empty-state">请选择文档并执行处理步骤</div>}
      </section>
    </>
  )
}
