import { useCallback, useEffect, useMemo, useState } from "react"
import { MessageSquarePlus, RefreshCw, Send } from "lucide-react"
import {
  chatPersistent,
  chatStateless,
  createConversation,
  getConversationMessages,
  listConversations,
  toApiError,
} from "../api/client"
import type {
  ApiError,
  ConversationMessage,
  ConversationSummary,
  RagChatResponse,
  TemporaryHistoryMessage,
} from "../api/types"
import {
  ErrorBanner,
  LoadingButton,
  MessageList,
  PageHeader,
  SourceCard,
  WarningList,
} from "../components/ui"

export function ChatPage({
  selectedConversationId,
  onSelectConversation,
}: {
  selectedConversationId: string | null
  onSelectConversation: (conversationId: string | null) => void
}) {
  const [conversations, setConversations] = useState<ConversationSummary[]>([])
  const [persistentMessages, setPersistentMessages] = useState<ConversationMessage[]>([])
  const [temporaryHistory, setTemporaryHistory] = useState<TemporaryHistoryMessage[]>([])
  const [question, setQuestion] = useState("")
  const [newTitle, setNewTitle] = useState("")
  const [result, setResult] = useState<RagChatResponse | null>(null)
  const [error, setError] = useState<ApiError | null>(null)
  const [loading, setLoading] = useState(false)
  const [creating, setCreating] = useState(false)
  const [messagesLoading, setMessagesLoading] = useState(false)
  const [retrievalTopN, setRetrievalTopN] = useState(20)
  const [rerankTopK, setRerankTopK] = useState(5)
  const [useRerank, setUseRerank] = useState(true)
  const [useQueryCondense, setUseQueryCondense] = useState(true)

  const refreshConversations = useCallback(async () => {
    try {
      const response = await listConversations()
      setConversations(response.conversations)
      if (
        selectedConversationId &&
        !response.conversations.some((item) => item.conversation_id === selectedConversationId)
      ) {
        onSelectConversation(null)
      }
    } catch (caught) {
      setError(toApiError(caught, "会话列表加载失败。"))
    }
  }, [onSelectConversation, selectedConversationId])

  const refreshMessages = useCallback(async (conversationId: string) => {
    setMessagesLoading(true)
    try {
      const response = await getConversationMessages(conversationId)
      setPersistentMessages(response.messages)
      setError(null)
    } catch (caught) {
      setPersistentMessages([])
      setError(toApiError(caught, "会话消息加载失败。"))
    } finally {
      setMessagesLoading(false)
    }
  }, [])

  useEffect(() => {
    void refreshConversations()
  }, [refreshConversations])

  useEffect(() => {
    setTemporaryHistory([])
    setPersistentMessages([])
    setResult(null)
    setError(null)
    if (selectedConversationId) {
      void refreshMessages(selectedConversationId)
    }
  }, [refreshMessages, selectedConversationId])

  async function handleCreateConversation() {
    setCreating(true)
    try {
      const created = await createConversation(newTitle)
      setNewTitle("")
      setTemporaryHistory([])
      onSelectConversation(created.conversation_id)
      await refreshConversations()
    } catch (caught) {
      setError(toApiError(caught, "创建会话失败。"))
    } finally {
      setCreating(false)
    }
  }

  function handleModeChange(value: string) {
    setTemporaryHistory([])
    setPersistentMessages([])
    setResult(null)
    setError(null)
    onSelectConversation(value || null)
  }

  async function handleSend() {
    const currentQuestion = question.trim()
    if (!currentQuestion) return
    setLoading(true)
    try {
      const options = {
        retrieval_top_n: retrievalTopN,
        rerank_top_k: rerankTopK,
        use_rerank: useRerank,
        use_query_condense: useQueryCondense,
      }
      const response = selectedConversationId
        ? await chatPersistent(currentQuestion, selectedConversationId, options)
        : await chatStateless(currentQuestion, temporaryHistory.slice(-50), options)

      setResult(response)
      setQuestion("")
      setError(null)
      if (selectedConversationId) {
        await refreshMessages(selectedConversationId)
      } else {
        setTemporaryHistory((history) => [
          ...history,
          { role: "user", content: currentQuestion },
          { role: "assistant", content: response.answer },
        ])
      }
    } catch (caught) {
      setError(toApiError(caught, "RAG 问答失败，请稍后重试。"))
    } finally {
      setLoading(false)
    }
  }

  const displayMessages = useMemo(
    () => selectedConversationId
      ? persistentMessages.map((message) => ({
          id: message.message_id,
          role: message.role,
          content: message.content,
          createdAt: message.created_at,
        }))
      : temporaryHistory,
    [persistentMessages, selectedConversationId, temporaryHistory],
  )

  return (
    <>
      <PageHeader
        title="RAG 问答"
        description="在临时多轮模式或 SQLite 持久化会话中提问。"
        actions={
          selectedConversationId ? (
            <LoadingButton className="secondary-button" loading={messagesLoading} onClick={() => void refreshMessages(selectedConversationId)} type="button">
              <RefreshCw size={17} /> 刷新消息
            </LoadingButton>
          ) : null
        }
      />
      <ErrorBanner error={error} />

      <div className="chat-layout">
        <section className="chat-main">
          <div className="content-section chat-controls">
            <div className="conversation-control">
              <label htmlFor="chat-mode">会话模式</label>
              <select id="chat-mode" onChange={(event) => handleModeChange(event.target.value)} value={selectedConversationId || ""}>
                <option value="">临时会话（Stateless）</option>
                {conversations.map((conversation) => (
                  <option key={conversation.conversation_id} value={conversation.conversation_id}>
                    {conversation.title} · {conversation.message_count} 条消息
                  </option>
                ))}
              </select>
            </div>
            <div className="create-inline">
              <input maxLength={120} onChange={(event) => setNewTitle(event.target.value)} placeholder="新会话标题" value={newTitle} />
              <LoadingButton className="secondary-button" loading={creating} onClick={() => void handleCreateConversation()} type="button">
                <MessageSquarePlus size={17} /> 新建
              </LoadingButton>
            </div>
          </div>

          <section className="content-section chat-history">
            <div className="section-heading">
              <div><h2>消息</h2><p>{selectedConversationId ? "历史由后端 SQLite 提供" : "历史仅保留在当前页面"}</p></div>
            </div>
            <MessageList messages={displayMessages} />
          </section>

          <section className="content-section composer">
            <label htmlFor="question">问题</label>
            <textarea id="question" maxLength={8000} onChange={(event) => setQuestion(event.target.value)} placeholder="输入你的问题..." rows={4} value={question} />
            <div className="composer-footer">
              <span>{question.length} / 8000</span>
              <LoadingButton className="primary-button" disabled={!question.trim()} loading={loading} onClick={() => void handleSend()} type="button">
                <Send size={17} /> 发送
              </LoadingButton>
            </div>
          </section>
        </section>

        <aside className="chat-sidebar">
          <section className="content-section settings-panel">
            <div className="section-heading"><h2>检索设置</h2></div>
            <label>Retrieval Top N<input max={100} min={1} onChange={(event) => setRetrievalTopN(Number(event.target.value))} type="number" value={retrievalTopN} /></label>
            <label>Rerank Top K<input max={100} min={1} onChange={(event) => setRerankTopK(Number(event.target.value))} type="number" value={rerankTopK} /></label>
            <label className="toggle-row"><input checked={useRerank} onChange={(event) => setUseRerank(event.target.checked)} type="checkbox" /><span>启用 Reranker</span></label>
            <label className="toggle-row"><input checked={useQueryCondense} onChange={(event) => setUseQueryCondense(event.target.checked)} type="checkbox" /><span>启用问题改写</span></label>
          </section>

          {result ? (
            <section className="content-section answer-panel">
              <div className="section-heading"><h2>本次回答</h2></div>
              <p className="answer-text">{result.answer}</p>
              <WarningList warnings={result.warnings} />
              <dl className="compact-meta result-meta">
                <div><dt>原问题</dt><dd>{result.original_question}</dd></div>
                <div><dt>检索问题</dt><dd>{result.standalone_query}</dd></div>
                <div><dt>发生改写</dt><dd>{result.query_was_rewritten ? "是" : "否"}</dd></div>
                <div><dt>问题改写</dt><dd>{result.use_query_condense ? "启用" : "关闭"}</dd></div>
                <div><dt>Reranker</dt><dd>{result.use_rerank ? (result.used_reranker ? "已使用" : "fallback") : "关闭"}</dd></div>
                <div><dt>模型</dt><dd>{result.model || "无"}</dd></div>
                <div><dt>耗时</dt><dd>{result.latency_ms} ms</dd></div>
                <div><dt>来源数</dt><dd>{result.sources.length}</dd></div>
                <div><dt>保存</dt><dd>{selectedConversationId ? (result.saved ? "已保存" : "未确认") : "临时模式"}</dd></div>
              </dl>
              {result.usage ? <details><summary>Token 使用</summary><pre>{JSON.stringify(result.usage, null, 2)}</pre></details> : null}
            </section>
          ) : null}
        </aside>
      </div>

      {result ? (
        <section className="content-section sources-section">
          <div className="section-heading"><h2>来源</h2><span>{result.sources.length} 条</span></div>
          {result.sources.length ? (
            <div className="source-grid">{result.sources.map((source) => <SourceCard key={source.source_id} source={source} />)}</div>
          ) : <div className="empty-state">无可用来源</div>}
        </section>
      ) : null}
    </>
  )
}
