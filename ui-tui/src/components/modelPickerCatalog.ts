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

/** While mounted, re-reads `model.options` on every `model_catalog.changed` and hands the reply to
 *  `apply`; a failed re-read keeps the list already on screen. Only the newest request's reply is
 *  applied. The returned `supersede` drops every reply still in flight: call it after changing the
 *  list locally (a saved key, a disconnect), since a reply begun earlier would undo that change. */
export function useCatalogChanges(
  gw: GatewayClient,
  sessionId: string | null,
  apply: (next: ModelOptionsResult) => void
): () => void {
  const onReply = useEffectEvent(apply)
  const generation = useRef(0)

  useEffect(() => {
    const replies = generation

    const onEvent = (ev: AnyGatewayEvent) => {
      if (ev.type !== 'model_catalog.changed') {
        return
      }

      const asked = ++replies.current

      gw.request<ModelOptionsResult>('model.options', modelOptionsParams(sessionId))
        .then(raw => {
          const r = asRpcResult<ModelOptionsResult>(raw)

          if (r && asked === replies.current) {
            onReply(r)
          }
        })
        .catch(() => undefined)
    }

    gw.on('event', onEvent)

    return () => {
      replies.current++
      gw.off('event', onEvent)
    }
  }, [gw, sessionId])

  return useCallback(() => {
    generation.current++
  }, [])
}
