import { useCallback, useEffect, useState } from "react"
import { getPublicConfig, healthCheck, isApiError } from "../api/client"
import type { ApiError, HealthResponse, PublicConfig } from "../api/types"

export function useSystemStatus() {
  const [health, setHealth] = useState<HealthResponse | null>(null)
  const [config, setConfig] = useState<PublicConfig | null>(null)
  const [healthError, setHealthError] = useState<ApiError | null>(null)
  const [configError, setConfigError] = useState<ApiError | null>(null)
  const [loading, setLoading] = useState(true)

  const refresh = useCallback(async () => {
    setLoading(true)
    const [healthResult, configResult] = await Promise.allSettled([
      healthCheck(),
      getPublicConfig(),
    ])

    if (healthResult.status === "fulfilled") {
      setHealth(healthResult.value)
      setHealthError(null)
    } else {
      setHealth(null)
      setHealthError(
        isApiError(healthResult.reason)
          ? healthResult.reason
          : { status: 0, code: "HEALTH_FAILED", message: "健康检查失败。" },
      )
    }

    if (configResult.status === "fulfilled") {
      setConfig(configResult.value)
      setConfigError(null)
    } else {
      setConfig(null)
      setConfigError(
        isApiError(configResult.reason)
          ? configResult.reason
          : { status: 0, code: "CONFIG_FAILED", message: "公共配置加载失败。" },
      )
    }
    setLoading(false)
  }, [])

  useEffect(() => {
    void refresh()
  }, [refresh])

  return { health, config, healthError, configError, loading, refresh }
}
