import type { ModelOptionProvider, ProviderUsage } from '@hermes/shared'
import { useEffect, useEffectEvent, useMemo, useState } from 'react'

import { modelOptionsQueryKey, type ModelOptionsRequest, requestModelOptions } from '@/lib/model-options'

interface PickerRequest extends ModelOptionsRequest {
  ownerConnectionId?: null | string
  open?: boolean
}

/** A signed-in, single-account row (never a user-defined endpoint or a multi-account pool). */
export function isSingleAccountRow(row: ModelOptionProvider) {
  return !row.is_user_defined && row.authenticated !== false && !row.usage?.accounts?.length
}

/** The provider declared a persistent pooled allowance (`account_usage_policy().display_mode`). */
export function hasPersistentUsage(row: ModelOptionProvider) {
  return isSingleAccountRow(row) && row.usage?.display_mode === 'persistent'
}

function isOnDemand(row: ModelOptionProvider) {
  return isSingleAccountRow(row) && row.usage?.on_demand === true
}

// An open, not a query invalidation, owns this read. One scoped `picker_usage` request, only when
// a catalog row asks for on-demand usage: a catalog without such rows (or an older backend that
// never sends `on_demand`) makes no extra request. The response never enters the catalog cache.
export function usePickerUsage(rows: ModelOptionProvider[] | undefined, options: PickerRequest) {
  const { open = true, ownerConnectionId, profile, sessionId } = options

  const scope =
    open && rows?.some(isOnDemand) ? JSON.stringify(modelOptionsQueryKey(profile, sessionId, ownerConnectionId)) : null

  const [detail, setDetail] = useState<{
    scope: string
    bySlug: null | Map<string, ProviderUsage>
  }>()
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
          const bySlug = new Map<string, ProviderUsage>()

          for (const row of result.providers ?? []) {
            if (row.slug && row.usage) {
              bySlug.set(row.slug, row.usage)
            }
          }

          setDetail({ scope, bySlug })
        }
      })
      .catch(() => {
        if (active) {
          setDetail({ scope, bySlug: null })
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
      if (!isOnDemand(row)) {
        return row
      }

      // A failed read, or a row the backend did not answer for, is unavailable — never a stale gauge.
      const fetched = detail.bySlug?.get(row.slug) ?? { unavailable: true }

      return { ...row, usage: { ...row.usage, ...fetched } }
    })
  }, [detail, rows, scope])
}
