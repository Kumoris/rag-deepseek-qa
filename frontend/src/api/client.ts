import type {
  ApiError,
  ChatOptions,
  ChunkDocumentResponse,
  ConversationListResponse,
  ConversationMessagesResponse,
  ConversationSummary,
  DeleteConversationResponse,
  DocumentDeleteResponse,
  DocumentListResponse,
  DocumentRecord,
  HealthResponse,
  IndexDocumentResponse,
  ParseDocumentResponse,
  PublicConfig,
  RagChatResponse,
  TemporaryHistoryMessage,
} from "./types"

export const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL || "http://localhost:8000"

function safeText(value: unknown, fallback: string): string {
  return typeof value === "string" && value.trim() ? value : fallback
}

function normalizeApiError(data: unknown, status: number): ApiError {
  const record =
    typeof data === "object" && data !== null
      ? (data as Record<string, unknown>)
      : {}
  const detail =
    typeof record.detail === "object" && record.detail !== null
      ? (record.detail as Record<string, unknown>)
      : {}

  if (status === 422) {
    return {
      status,
      code: "VALIDATION_ERROR",
      message: "请求参数无效，请检查输入范围。",
    }
  }

  return {
    status,
    code: safeText(
      record.error_code ?? record.code ?? detail.error_code ?? detail.code,
      "REQUEST_FAILED",
    ),
    message: safeText(record.message ?? detail.message, "请求失败，请稍后重试。"),
  }
}

export function isApiError(error: unknown): error is ApiError {
  return (
    typeof error === "object" &&
    error !== null &&
    typeof (error as ApiError).status === "number" &&
    typeof (error as ApiError).code === "string"
  )
}

export function toApiError(error: unknown, message = "请求失败，请稍后重试。"): ApiError {
  return isApiError(error)
    ? error
    : { status: 0, code: "REQUEST_FAILED", message }
}
async function apiFetch<T>(
  path: string,
  options: RequestInit = {},
): Promise<T> {
  let response: Response
  try {
    response = await fetch(`${API_BASE_URL}${path}`, {
      ...options,
      headers: {
        ...(options.body instanceof FormData
          ? {}
          : { "Content-Type": "application/json" }),
        ...options.headers,
      },
    })
  } catch {
    throw {
      status: 0,
      code: "BACKEND_UNREACHABLE",
      message: "无法连接后端，请检查后端服务和 VITE_API_BASE_URL。",
    } satisfies ApiError
  }

  const text = await response.text()
  let data: unknown = null
  if (text) {
    try {
      data = JSON.parse(text)
    } catch {
      data = null
    }
  }

  if (!response.ok) {
    throw normalizeApiError(data, response.status)
  }
  return data as T
}

export const healthCheck = () => apiFetch<HealthResponse>("/health")
export const getPublicConfig = () =>
  apiFetch<PublicConfig>("/api/config/public")

export const listDocuments = () =>
  apiFetch<DocumentListResponse>("/api/documents")

export function uploadDocument(file: File) {
  const formData = new FormData()
  formData.append("file", file)
  return apiFetch<DocumentRecord>("/api/documents/upload", {
    method: "POST",
    body: formData,
  })
}

export const deleteDocument = (documentId: string) =>
  apiFetch<DocumentDeleteResponse>(`/api/documents/${documentId}`, {
    method: "DELETE",
  })

export const parseDocument = (documentId: string) =>
  apiFetch<ParseDocumentResponse>(`/api/documents/${documentId}/parse`, {
    method: "POST",
  })

export const chunkDocument = (documentId: string) =>
  apiFetch<ChunkDocumentResponse>(`/api/documents/${documentId}/chunk`, {
    method: "POST",
  })

export const indexDocument = (documentId: string) =>
  apiFetch<IndexDocumentResponse>(`/api/documents/${documentId}/index`, {
    method: "POST",
  })

export const listConversations = () =>
  apiFetch<ConversationListResponse>("/api/conversations")

export const createConversation = (title: string) =>
  apiFetch<ConversationSummary>("/api/conversations", {
    method: "POST",
    body: JSON.stringify({ title: title.trim() || null }),
  })

export const getConversationMessages = (conversationId: string) =>
  apiFetch<ConversationMessagesResponse>(
    `/api/conversations/${conversationId}/messages`,
  )

export const deleteConversation = (conversationId: string) =>
  apiFetch<DeleteConversationResponse>(
    `/api/conversations/${conversationId}`,
    { method: "DELETE" },
  )

export function chatPersistent(
  question: string,
  conversationId: string,
  options: ChatOptions,
) {
  return apiFetch<RagChatResponse>("/api/chat/rag", {
    method: "POST",
    body: JSON.stringify({
      question,
      conversation_id: conversationId,
      ...options,
    }),
  })
}

export function chatStateless(
  question: string,
  history: TemporaryHistoryMessage[],
  options: ChatOptions,
) {
  return apiFetch<RagChatResponse>("/api/chat/rag", {
    method: "POST",
    body: JSON.stringify({
      question,
      conversation_id: null,
      history,
      ...options,
    }),
  })
}

