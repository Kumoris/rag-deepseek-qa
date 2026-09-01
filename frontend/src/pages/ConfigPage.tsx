import { RefreshCw } from "lucide-react"
import { ErrorBanner, LoadingButton, PageHeader, StatusBadge } from "../components/ui"
import { useSystemStatus } from "../hooks/useSystemStatus"

function show(value: unknown) {
  return value === null || value === undefined || value === "" ? "未知" : String(value)
}

export function ConfigPage() {
  const { health, config, healthError, configError, loading, refresh } = useSystemStatus()
  const rows = [
    ["应用名称", config?.app_name],
    ["应用版本", config?.app_version],
    ["运行环境", config?.env],
    ["对话模型", config?.chat_model],
    ["Embedding 模型", config?.embedding_model],
    ["Reranker 模型", config?.reranker_model],
    ["Retrieval Top N", config?.retrieval_top_n],
    ["Rerank Top K", config?.rerank_top_k],
    ["Query Condensation", config ? (config.query_condense_enabled ? "已启用" : "已关闭") : null],
    ["DeepSeek 凭据", config ? (config.has_deepseek_api_key ? "已配置" : "未配置") : null],
    ["RAG 日志正文", config ? (config.rag_log_content_enabled ? "已启用" : "默认不记录") : null],
    ["RAG 日志 API", config ? (config.rag_logs_api_enabled ? "已启用" : "默认关闭") : null],
    ["不安全来源", config ? (config.rag_allow_unsafe_sources ? "允许并警告" : "默认剔除") : null],
    ["严格引用", config ? (config.rag_require_valid_citations ? "已启用" : "已关闭") : null],
    ["最大检索距离", config?.retrieval_max_distance ?? "未校准"],
    ["最小重排分数", config?.rerank_min_score ?? "未校准"],
  ]

  return (
    <>
      <PageHeader
        title="系统配置"
        description="只读展示后端公开白名单配置，不包含密钥或服务器路径。"
        actions={
          <LoadingButton className="secondary-button" loading={loading} onClick={() => void refresh()} type="button">
            <RefreshCw size={17} /> 刷新
          </LoadingButton>
        }
      />
      <ErrorBanner error={healthError} />
      <ErrorBanner error={configError} />
      <section className="content-section">
        <div className="section-heading">
          <h2>运行状态</h2>
          {health ? <StatusBadge value={health.status} /> : <span>未连接</span>}
        </div>
        <dl className="config-table">
          {rows.map(([label, rowValue]) => (
            <div key={String(label)}>
              <dt>{label}</dt>
              <dd>{show(rowValue)}</dd>
            </div>
          ))}
        </dl>
      </section>
    </>
  )
}
