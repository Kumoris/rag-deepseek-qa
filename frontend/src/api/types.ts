export interface ApiError {
  status: number
  code: string
  message: string
}

export interface HealthResponse {
  status: string
}

export interface PublicConfig {
  app_name: string
  app_version: string
  env: string
  deepseek_api_docs_url: string
  chat_model: string
  embedding_model: string
  reranker_model: string
  max_upload_size_mb: number
  chunk_size: number
  chunk_overlap: number
  retrieval_top_n: number
  rerank_top_k: number
  rerank_enabled: boolean
  query_condense_enabled: boolean
  query_condense_history_turns: number
  query_condense_model: string
  has_deepseek_api_key: boolean
  rag_log_content_enabled: boolean
  rag_logs_api_enabled: boolean
  rag_allow_unsafe_sources: boolean
  rag_require_valid_citations: boolean
  retrieval_max_distance: number | null
  rerank_min_score: number | null
}

export interface DocumentRecord {
  document_id: string
  original_filename: string
  stored_filename: string
  file_ext: string
  mime_type: string | null
  file_size: number
  status: string
  created_at: string
  updated_at: string
  parsed_file: string | null
  parsed_at: string | null
  page_count: number | null
  total_chars: number | null
  parse_error: string | null
  chunk_file: string | null
  chunked_at: string | null
  chunk_count: number | null
  chunk_size: number | null
  chunk_overlap: number | null
  chunk_error: string | null
  indexed_at: string | null
  indexed_chunk_count: number | null
  embedding_model: string | null
  embedding_dimension: number | null
  vector_collection: string | null
  index_error: string | null
}

export interface DocumentListResponse {
  documents: DocumentRecord[]
  total: number
}

export interface DocumentDeleteResponse {
  document_id: string
  deleted: boolean
}

export interface ParseDocumentResponse {
  document_id: string
  status: string
  page_count: number
  total_chars: number
  parsed_file: string
}

export interface ChunkDocumentResponse {
  document_id: string
  status: string
  chunk_count: number
  chunk_file: string
  chunk_size: number
  chunk_overlap: number
}

export interface IndexDocumentResponse {
  document_id: string
  status: string
  collection: string
  embedding_model: string
  embedding_dimension: number
  indexed_chunk_count: number
  indexed_at: string
}

export interface ConversationSummary {
  conversation_id: string
  title: string
  created_at: string
  updated_at: string
  message_count: number
}

export interface ConversationListResponse {
  conversations: ConversationSummary[]
  limit: number
  offset: number
  total: number
}

export interface ConversationMessage {
  message_id: string
  conversation_id: string
  sequence: number
  role: "user" | "assistant"
  content: string
  metadata: Record<string, unknown>
  created_at: string
}

export interface ConversationMessagesResponse {
  conversation_id: string
  messages: ConversationMessage[]
  limit: number
  offset: number
  total: number
}

export interface DeleteConversationResponse {
  conversation_id: string
  deleted: boolean
}

export interface TemporaryHistoryMessage {
  role: "user" | "assistant"
  content: string
}

export interface RagSource {
  source_id: string
  chunk_id: string
  document_id: string | null
  original_filename: string | null
  page_number: number | null
  chunk_index: number | null
  retrieval_distance: number
  retrieval_rank: number
  rerank_score: number | null
  rerank_rank: number | null
  text_preview: string
  metadata: Record<string, unknown>
}

export interface RagChatResponse {
  answer: string
  original_question: string
  standalone_query: string
  query_was_rewritten: boolean
  use_query_condense: boolean
  retrieval_top_n: number
  rerank_top_k: number
  use_rerank: boolean
  used_reranker: boolean
  sources: RagSource[]
  model: string | null
  usage: Record<string, unknown> | null
  latency_ms: number
  warnings: string[]
  conversation_id: string | null
  saved: boolean
  user_message_id: string | null
  assistant_message_id: string | null
}

export interface ChatOptions {
  retrieval_top_n: number
  rerank_top_k: number
  use_rerank: boolean
  use_query_condense: boolean
}

export interface RagLogRecord {
  log_id: string
  created_at: string
  content_logged: boolean
  original_question: string | null
  standalone_query: string | null
  answer: string | null
  final_source_previews: string[]
  candidate_chunk_ids: string[]
  retrieval_distances: Array<number | null>
  reranked_chunk_ids: string[]
  rerank_scores: Array<number | null>
  final_source_ids: string[]
  final_chunk_ids: string[]
  warnings: string[]
  model: string | null
  usage: Record<string, unknown> | null
  latency_ms: number
  conversation_id: string | null
}
