import type { ModelOptionProvider, ModelOptionsResult, ProviderUsage } from '@hermes/shared'
import type { UseQueryResult } from '@tanstack/react-query'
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

// The gateway answers from its cache and reads the accounts in the background, one after another.
const CATCH_UP_DELAYS_MS = [2_000, 3_000, 5_000, 8_000, 13_000]

function isUsagePending(row: ModelOptionProvider) {
  return row.usage_pending || row.usage?.accounts?.some(account => account.state === 'unknown')
}

interface PickerCatchUpOptions {
  open?: boolean
  includeUsage?: boolean
}

/** The retries are bounded because a provider without a usage API can leave accounts unknown indefinitely. */
export function usePickerCatchUp(
  { data, refetch }: Pick<UseQueryResult<ModelOptionsResult>, 'data' | 'refetch'>,
  { open = true, includeUsage = true }: PickerCatchUpOptions = {}
) {
  const rows = data?.providers
  const pending = open && Boolean(rows?.some(row => row.catalog_status === 'pending'))
  const waiting = pending || (open && includeUsage && Boolean(rows?.some(isUsagePending)))
  const reread = useEffectEvent(() => void refetch({ cancelRefetch: false }))

  useEffect(() => {
    if (!waiting) {
      return
    }

    if (pending) {
      reread()
    }

    let elapsed = 0
    const timers = CATCH_UP_DELAYS_MS.map(delay => setTimeout(reread, (elapsed += delay)))

    return () => timers.forEach(clearTimeout)
  }, [pending, waiting])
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
