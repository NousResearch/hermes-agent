import type { ModelOptionProvider, ProviderUsage } from '@hermes/shared'
import { useEffect, useEffectEvent, useMemo, useState } from 'react'

import { modelOptionsQueryKey, type ModelOptionsRequest, requestModelOptions } from '@/lib/model-options'

interface PickerRequest extends ModelOptionsRequest {
  ownerConnectionId?: null | string
  open?: boolean
}

export function isUltraLogin(row: ModelOptionProvider) {
  return (
    !row.is_user_defined &&
    row.authenticated !== false &&
    !row.usage?.accounts?.length &&
    row.slug === 'google-ai-ultra'
  )
}

// An open, not a query invalidation, owns this read. Never put a response for an old
// login in the catalog cache or replace a newer model list with its slower copy.
export function usePickerUsage(rows: ModelOptionProvider[] | undefined, options: PickerRequest) {
  const { open = true, ownerConnectionId, profile, sessionId } = options
  const scope =
    open && rows?.some(row => isUltraLogin(row) && row.usage?.on_demand)
      ? JSON.stringify(modelOptionsQueryKey(profile, sessionId, ownerConnectionId))
      : null
  const [detail, setDetail] = useState<{ scope: string; usage?: ProviderUsage | null }>()
  const load = useEffectEvent(() => requestModelOptions({ ...options, pickerUsage: true }))

  useEffect(() => {
    setDetail(undefined)
    if (!scope) {
      return
    }
    let active = true
    void load()
      .then(result => {
        if (active) {
          setDetail({ scope, usage: result.providers.find(isUltraLogin)?.usage })
        }
      })
      .catch(() => {
        if (active) {
          setDetail({ scope, usage: { unavailable: true } })
        }
      })
    return () => {
      active = false
    }
  }, [scope])

  return useMemo(() => {
    if (!detail || detail.scope !== scope) {
      return rows
    }
    return rows?.map(row => {
      return isUltraLogin(row) && detail.usage ? { ...row, usage: detail.usage } : row
    })
  }, [detail, rows, scope])
}
