import type { ButtonHTMLAttributes, ReactNode } from "react"
import {
  Bot,
  Clock3,
  Database,
  FileText,
  Home,
  LoaderCircle,
  MessageSquareText,
  Settings,
  SlidersHorizontal,
  TriangleAlert,
} from "lucide-react"
import type {
  ApiError,
  ConversationMessage,
  RagSource,
  TemporaryHistoryMessage,
} from "../api/types"
import { formatDate } from "../utils/format"

export type PageId =
  | "home"
  | "documents"
  | "processing"
  | "chat"
  | "conversations"
  | "config"

const navigation: Array<{
  id: PageId
  label: string
  icon: typeof Home
}> = [
  { id: "home", label: "首页", icon: Home },
  { id: "documents", label: "文档", icon: FileText },
  { id: "processing", label: "文档处理", icon: SlidersHorizontal },
  { id: "chat", label: "RAG 问答", icon: Bot },
  { id: "conversations", label: "会话历史", icon: MessageSquareText },
  { id: "config", label: "配置", icon: Settings },
]

export function Layout({
  page,
  onNavigate,
  children,
}: {
  page: PageId
  onNavigate: (page: PageId) => void
  children: ReactNode
}) {
  return (
    <div className="app-frame">
      <aside className="sidebar">
        <div className="brand">
          <span className="brand-mark"><Database size={19} /></span>
          <div>
            <strong>DeepSeek RAG QA</strong>
            <span>知识库工作台</span>
          </div>
        </div>
        <nav aria-label="主导航">
          {navigation.map((item) => {
            const Icon = item.icon
            return (
              <button
                className={`nav-item ${page === item.id ? "active" : ""}`}
                key={item.id}
                onClick={() => onNavigate(item.id)}
                type="button"
              >
                <Icon size={18} />
                <span>{item.label}</span>
              </button>
            )
          })}
        </nav>
        <p className="sidebar-note">前端仅连接本项目 FastAPI 后端</p>
      </aside>
      <main className="main-content">{children}</main>
    </div>
  )
}

export function PageHeader({
  title,
  description,
  actions,
}: {
  title: string
  description: string
  actions?: ReactNode
}) {
  return (
    <header className="page-header">
      <div>
        <h1>{title}</h1>
        <p>{description}</p>
      </div>
      {actions ? <div className="page-actions">{actions}</div> : null}
    </header>
  )
}

export function ErrorBanner({ error }: { error: ApiError | null }) {
  if (!error) return null
  return (
    <div className="error-banner" role="alert">
      <TriangleAlert size={18} />
      <div>
        <strong>{error.code}</strong>
        <span>{error.message}</span>
        <small>HTTP {error.status || "未连接"}</small>
      </div>
    </div>
  )
}

export function LoadingButton({
  loading,
  children,
  ...props
}: ButtonHTMLAttributes<HTMLButtonElement> & {
  loading: boolean
  children: ReactNode
}) {
  return (
    <button {...props} disabled={loading || props.disabled}>
      {loading ? <LoaderCircle className="spin" size={17} /> : null}
      {children}
    </button>
  )
}

const warningMessages: Record<string, string> = {
  RAG_SOURCE_POSSIBLE_PROMPT_INJECTION_EXCLUDED: "已剔除疑似包含提示词注入的来源。",
  RAG_SOURCE_PROMPT_INJECTION_SCAN_MISSING_EXCLUDED: "已剔除缺少安全扫描标记的来源。",
  RETRIEVAL_DISTANCE_THRESHOLD_FILTERED: "部分候选未通过检索距离门槛。",
  RERANK_SCORE_THRESHOLD_FILTERED: "部分候选未通过重排分数门槛。",
  RAG_NO_SOURCE_PASSED_QUALITY_GATE: "没有来源通过相关性门槛。",
  RAG_ANSWER_REJECTED_INVALID_CITATION: "模型回答因缺失或包含非法引用而被拒绝。",
}

export function WarningList({ warnings }: { warnings: string[] }) {
  if (!warnings.length) return null
  return (
    <div className="warning-list">
      <strong><TriangleAlert size={17} /> 提示</strong>
      <ul>
        {warnings.map((warning) => (
          <li key={warning}>{warningMessages[warning] || warning}</li>
        ))}
      </ul>
    </div>
  )
}

export function SourceCard({ source }: { source: RagSource }) {
  return (
    <article className="source-card">
      <header>
        <strong>[{source.source_id}]</strong>
        <span>{source.original_filename || "未知文件"}</span>
      </header>
      <dl className="compact-meta">
        <div><dt>页码</dt><dd>{source.page_number ?? "未知"}</dd></div>
        <div><dt>Chunk</dt><dd>{source.chunk_index ?? "未知"}</dd></div>
        <div><dt>检索距离</dt><dd>{source.retrieval_distance.toFixed(4)} · 越小越相似</dd></div>
        <div><dt>检索排名</dt><dd>{source.retrieval_rank}</dd></div>
        <div><dt>重排分数</dt><dd>{source.rerank_score === null ? "未使用 / fallback" : `${source.rerank_score.toFixed(4)} · 越大越相关`}</dd></div>
        <div><dt>重排排名</dt><dd>{source.rerank_rank ?? "无"}</dd></div>
      </dl>
      <p className="source-preview">{source.text_preview}</p>
    </article>
  )
}

export type DisplayMessage = Pick<
  ConversationMessage | TemporaryHistoryMessage,
  "role" | "content"
> & {
  id?: string
  createdAt?: string
  metadata?: Record<string, unknown>
}

export function MessageList({ messages }: { messages: DisplayMessage[] }) {
  if (!messages.length) {
    return <div className="empty-state">暂无消息</div>
  }
  return (
    <div className="message-list">
      {messages.map((message, index) => (
        <article
          className={`message ${message.role}`}
          key={message.id || `${message.role}-${index}`}
        >
          <header>
            <strong>{message.role === "user" ? "用户" : "助手"}</strong>
            {message.createdAt ? <span><Clock3 size={13} /> {formatDate(message.createdAt)}</span> : null}
          </header>
          <p>{message.content}</p>
          {message.metadata && Object.keys(message.metadata).length ? (
            <details>
              <summary>消息元数据</summary>
              <pre>{JSON.stringify(message.metadata, null, 2)}</pre>
            </details>
          ) : null}
        </article>
      ))}
    </div>
  )
}

export function StatusBadge({ value }: { value: string }) {
  const normalized = value.toLowerCase()
  const tone = normalized === "indexed" || normalized === "ok" || normalized === "parsed" || normalized === "chunked"
    ? "success"
    : normalized === "failed"
      ? "danger"
      : "neutral"
  return <span className={`status-badge ${tone}`}>{value}</span>
}




