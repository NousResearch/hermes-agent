import { fuzzyRank } from '@hermes/shared/fuzzy'
import type { ModelOptionProvider, ModelOptionsResult } from '@hermes/shared/gateway-events'
import type { AnyGatewayEvent } from '@hermes/shared/gateway-types'
import { modelSearchText } from '@hermes/shared/model-search-text'
import { providerDisplayNames } from '@hermes/shared/provider-names'
import { useCallback, useEffect, useEffectEvent, useRef } from 'react'

import type { GatewayClient } from '../gatewayClient.js'
import { asRpcResult } from '../lib/rpc.js'

export type Stage = 'provider' | 'key' | 'model' | 'reasoning' | 'disconnect'

export type ProviderRow = { name: string; provider: ModelOptionProvider }

/** What the cursor is on, by identity rather than row number. */
export interface PickerCursor {
  filter: string
  modelId: string
  providerSlug: string
  stage: Stage
}

export function pickerProviderRows(providers: ModelOptionProvider[]): ProviderRow[] {
  const names = providerDisplayNames(providers)

  return providers.map((p, i) => ({ provider: p, name: names[i] ?? p.name ?? p.slug }))
}

/** The provider rows on screen: every row, or on the provider stage the fuzzy matches for `filter`
 *  (name + slug + model ids, so the name/provider pairing survives ranking). */
export function filterProviderRows(rows: ProviderRow[], stage: Stage, filter: string): ProviderRow[] {
  if (stage !== 'provider' || !filter.trim()) {
    return rows
  }

  return fuzzyRank(
    rows,
    filter,
    row => `${row.name} ${row.provider.slug} ${(row.provider.models ?? []).join(' ')}`
  ).map(r => r.item)
}

/** The model rows on screen. modelSearchText adds aliases for brand-less wire ids (e.g. Kimi Coding
 *  `k3` still matches a "kimi" query). */
export function filterModelRows(models: string[], stage: Stage, filter: string): string[] {
  if (stage !== 'model' || !filter.trim()) {
    return models
  }

  return fuzzyRank(models, filter, modelSearchText).map(r => r.item)
}

/** Row indices for `at` in a replaced provider list, under the same stage and filter: the same
 *  provider and model id when both are still listed, the first model row when the model is gone,
 *  and `providerIdx: -1` when the provider is gone. */
export function reanchorCursor(next: ModelOptionProvider[], at: PickerCursor) {
  const rows = filterProviderRows(pickerProviderRows(next), at.stage, at.filter)
  const providerIdx = rows.findIndex(row => row.provider.slug === at.providerSlug)
  const models = filterModelRows(rows[providerIdx]?.provider.models ?? [], at.stage, at.filter)

  return { modelIdx: Math.max(0, models.indexOf(at.modelId)), providerIdx }
}

export function providerIndexAfterClearingFilter(
  providerRows: ProviderRow[],
  provider: ModelOptionProvider | undefined
) {
  if (!provider) {
    return -1
  }

  return providerRows.findIndex(row => row.provider.slug === provider.slug)
}

// A type alias, not an interface: gw.request takes a Record<string, unknown>, which an interface
// (no implicit index signature) does not satisfy.
type ModelOptionsParams = {
  include_unconfigured: true
  refresh?: true
  session_id?: string
}

export function modelOptionsParams(sessionId: string | null, refresh = false): ModelOptionsParams {
  // The TUI picker shows the full provider universe with setup
  // affordances ("paste KEY to activate"), so opt into unconfigured
  // rows — the backend now defaults to the configured subset for
  // desktop chat pickers (#56974).
  const params: ModelOptionsParams = { include_unconfigured: true }

  if (sessionId) {
    params.session_id = sessionId
  }

  if (refresh) {
    params.refresh = true
  }

  return params
}

/** Keep the list dirty until a read completes on a list stage. A key save or disconnect
 *  supersedes older replies so they cannot undo a local provider change. */
export function useCatalogChanges(
  gw: GatewayClient,
  sessionId: string | null,
  apply: (next: ModelOptionsResult) => void,
  blocked = false
): () => void {
  const onReply = useEffectEvent(apply)
  const generation = useRef(0)
  const dirty = useRef(false)
  const supersede = useCallback(() => {
    generation.current++
  }, [])

  useEffect(() => {
    const refresh = () => {
      if (blocked) {
        return
      }

      const asked = ++generation.current
      void gw
        .request<ModelOptionsResult>('model.options', modelOptionsParams(sessionId))
        .catch(() => null)
        .then(raw => {
          if (asked !== generation.current) {
            return
          }

          dirty.current = false
          const r = asRpcResult<ModelOptionsResult>(raw)

          if (r) {
            onReply(r)
          }
        })
    }

    const onEvent = (ev: AnyGatewayEvent) => {
      if (ev.type === 'model_catalog.changed') {
        dirty.current = true
        refresh()
      }
    }

    gw.on('event', onEvent)
    if (dirty.current) {
      refresh()
    }

    return () => {
      supersede()
      gw.off('event', onEvent)
    }
  }, [blocked, gw, sessionId, supersede])

  return supersede
}
