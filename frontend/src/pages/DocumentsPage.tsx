import { useCallback, useEffect, useState } from "react"
import { FileUp, RefreshCw, Trash2 } from "lucide-react"
import {
  deleteDocument,
  listDocuments,
  toApiError,
  uploadDocument,
} from "../api/client"
import type { ApiError, DocumentRecord } from "../api/types"
import {
  ErrorBanner,
  LoadingButton,
  PageHeader,
  StatusBadge,
} from "../components/ui"
import { formatBytes, formatDate } from "../utils/format"

export function DocumentsPage() {
  const [documents, setDocuments] = useState<DocumentRecord[]>([])
  const [file, setFile] = useState<File | null>(null)
  const [lastUpload, setLastUpload] = useState<DocumentRecord | null>(null)
  const [error, setError] = useState<ApiError | null>(null)
  const [loading, setLoading] = useState(true)
  const [uploading, setUploading] = useState(false)
  const [deletingId, setDeletingId] = useState<string | null>(null)

  const refresh = useCallback(async () => {
    setLoading(true)
    try {
      const response = await listDocuments()
      setDocuments(response.documents)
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

  async function handleUpload() {
    if (!file) return
    setUploading(true)
    try {
      const uploaded = await uploadDocument(file)
      setLastUpload(uploaded)
      setFile(null)
      setError(null)
      await refresh()
    } catch (caught) {
      setError(toApiError(caught, "上传失败，请检查文件类型与大小。"))
    } finally {
      setUploading(false)
    }
  }

  async function handleDelete(document: DocumentRecord) {
    if (!window.confirm(`确认删除“${document.original_filename}”？`)) return
    setDeletingId(document.document_id)
    try {
      await deleteDocument(document.document_id)
      setError(null)
      await refresh()
    } catch (caught) {
      setError(toApiError(caught, "删除文档失败。"))
    } finally {
      setDeletingId(null)
    }
  }

  return (
    <>
      <PageHeader
        title="文档"
        description="上传知识库文件并管理现有文档。"
        actions={
          <LoadingButton className="secondary-button" loading={loading} onClick={() => void refresh()} type="button">
            <RefreshCw size={17} /> 刷新
          </LoadingButton>
        }
      />
      <ErrorBanner error={error} />

      <section className="content-section upload-section">
        <div className="section-heading">
          <div>
            <h2>上传文档</h2>
            <p>支持 PDF、TXT、Markdown，文件内容只发送至后端。</p>
          </div>
        </div>
        <div className="upload-row">
          <label className="file-picker">
            <FileUp size={19} />
            <span>{file?.name || "选择文件"}</span>
            <input
              accept=".pdf,.txt,.md,.markdown"
              onChange={(event) => setFile(event.target.files?.[0] || null)}
              type="file"
            />
          </label>
          <LoadingButton className="primary-button" disabled={!file} loading={uploading} onClick={() => void handleUpload()} type="button">
            上传
          </LoadingButton>
        </div>
        {lastUpload ? (
          <div className="success-note">
            已上传 {lastUpload.original_filename}，文档 ID：<code>{lastUpload.document_id}</code>
          </div>
        ) : null}
      </section>

      <section className="content-section">
        <div className="section-heading">
          <div>
            <h2>文档列表</h2>
            <p>共 {documents.length} 个文档</p>
          </div>
        </div>
        {documents.length ? (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>文件</th>
                  <th>状态</th>
                  <th>大小</th>
                  <th>更新时间</th>
                  <th className="actions-cell">操作</th>
                </tr>
              </thead>
              <tbody>
                {documents.map((document) => (
                  <tr key={document.document_id}>
                    <td>
                      <strong>{document.original_filename}</strong>
                      <small>{document.file_ext} · {document.document_id}</small>
                    </td>
                    <td><StatusBadge value={document.status} /></td>
                    <td>{formatBytes(document.file_size)}</td>
                    <td>{formatDate(document.updated_at)}</td>
                    <td className="actions-cell">
                      <LoadingButton
                        aria-label={`删除 ${document.original_filename}`}
                        className="icon-button danger-button"
                        loading={deletingId === document.document_id}
                        onClick={() => void handleDelete(document)}
                        title="删除文档"
                        type="button"
                      >
                        <Trash2 size={17} />
                      </LoadingButton>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <div className="empty-state">尚未上传文档</div>
        )}
      </section>
    </>
  )
}


