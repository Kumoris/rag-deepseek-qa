import { useCallback, useEffect, useState } from "react"
import { Eye, MessageSquarePlus, RefreshCw, Trash2 } from "lucide-react"
import {
  createConversation,
  deleteConversation,
  getConversationMessages,
  listConversations,
  toApiError,
} from "../api/client"
import type {
  ApiError,
  ConversationMessage,
  ConversationSummary,
} from "../api/types"
import {
  ErrorBanner,
  LoadingButton,
  MessageList,
  PageHeader,
} from "../components/ui"
import { formatDate } from "../utils/format"

export function ConversationsPage({
  selectedConversationId,
  onConversationDeleted,
}: {
  selectedConversationId: string | null
  onConversationDeleted: (conversationId: string) => void
}) {
  const [conversations, setConversations] = useState<ConversationSummary[]>([])
  const [messages, setMessages] = useState<ConversationMessage[]>([])
  const [viewingId, setViewingId] = useState<string | null>(null)
  const [title, setTitle] = useState("")
  const [error, setError] = useState<ApiError | null>(null)
  const [loading, setLoading] = useState(true)
  const [creating, setCreating] = useState(false)
  const [deletingId, setDeletingId] = useState<string | null>(null)
  const [messagesLoading, setMessagesLoading] = useState(false)

  const refresh = useCallback(async () => {
    setLoading(true)
    try {
      const response = await listConversations()
      setConversations(response.conversations)
      setError(null)
    } catch (caught) {
      setError(toApiError(caught, "会话列表加载失败。"))
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    void refresh()
  }, [refresh])

  async function handleCreate() {
    setCreating(true)
    try {
      await createConversation(title)
      setTitle("")
      setError(null)
      await refresh()
    } catch (caught) {
      setError(toApiError(caught, "创建会话失败。"))
    } finally {
      setCreating(false)
    }
  }

  async function viewMessages(conversationId: string) {
    setViewingId(conversationId)
    setMessagesLoading(true)
    setMessages([])
    try {
      const response = await getConversationMessages(conversationId)
      setMessages(response.messages)
      setError(null)
    } catch (caught) {
      setError(toApiError(caught, "会话消息加载失败。"))
    } finally {
      setMessagesLoading(false)
    }
  }

  async function handleDelete(conversation: ConversationSummary) {
    if (!window.confirm(`确认删除会话“${conversation.title}”？`)) return
    setDeletingId(conversation.conversation_id)
    try {
      await deleteConversation(conversation.conversation_id)
      if (viewingId === conversation.conversation_id) {
        setViewingId(null)
        setMessages([])
      }
      if (selectedConversationId === conversation.conversation_id) {
        onConversationDeleted(conversation.conversation_id)
      }
      setError(null)
      await refresh()
    } catch (caught) {
      setError(toApiError(caught, "删除会话失败。"))
    } finally {
      setDeletingId(null)
    }
  }

  return (
    <>
      <PageHeader
        title="会话历史"
        description="创建、查看和删除 SQLite 持久化会话。"
        actions={
          <LoadingButton className="secondary-button" loading={loading} onClick={() => void refresh()} type="button">
            <RefreshCw size={17} /> 刷新
          </LoadingButton>
        }
      />
      <ErrorBanner error={error} />

      <section className="content-section">
        <div className="create-row">
          <input
            aria-label="会话标题"
            maxLength={120}
            onChange={(event) => setTitle(event.target.value)}
            placeholder="会话标题，可留空"
            value={title}
          />
          <LoadingButton className="primary-button" loading={creating} onClick={() => void handleCreate()} type="button">
            <MessageSquarePlus size={17} /> 新建会话
          </LoadingButton>
        </div>
      </section>

      <div className="two-column-layout">
        <section className="content-section">
          <div className="section-heading"><h2>会话</h2><span>{conversations.length} 条</span></div>
          <div className="conversation-list">
            {conversations.map((conversation) => (
              <article className={`conversation-row ${viewingId === conversation.conversation_id ? "selected" : ""}`} key={conversation.conversation_id}>
                <div>
                  <strong>{conversation.title}</strong>
                  <span>{conversation.conversation_id}</span>
                  <small>更新于 {formatDate(conversation.updated_at)} · {conversation.message_count} 条消息</small>
                </div>
                <div className="row-actions">
                  <button className="icon-button" onClick={() => void viewMessages(conversation.conversation_id)} title="查看消息" type="button"><Eye size={17} /></button>
                  <LoadingButton className="icon-button danger-button" loading={deletingId === conversation.conversation_id} onClick={() => void handleDelete(conversation)} title="删除会话" type="button"><Trash2 size={17} /></LoadingButton>
                </div>
              </article>
            ))}
            {!conversations.length ? <div className="empty-state">暂无会话</div> : null}
          </div>
        </section>

        <section className="content-section message-panel">
          <div className="section-heading"><h2>消息</h2>{messagesLoading ? <span>加载中</span> : null}</div>
          <MessageList messages={messages.map((message) => ({
            id: message.message_id,
            role: message.role,
            content: message.content,
            metadata: message.metadata,
            createdAt: message.created_at,
          }))} />
        </section>
      </div>
    </>
  )
}


