import { fuzzyRank } from '@hermes/shared/fuzzy'
import type { ModelOptionProvider, ModelOptionsResult } from '@hermes/shared/gateway-events'
import type { AnyGatewayEvent } from '@hermes/shared/gateway-types'
import { modelSearchText } from '@hermes/shared/model-search-text'
import { providerDisplayNames } from '@hermes/shared/provider-names'
import { useCallback, useEffect, useEffectEvent, useRef, useState } from 'react'

import type { GatewayClient } from '../gatewayClient.js'
import { messages } from '../i18n/runtime.js'
import { asRpcResult, rpcErrorMessage } from '../lib/rpc.js'

export type Stage = 'provider' | 'key' | 'model' | 'reasoning' | 'disconnect'

export interface ProviderRow {
  name: string
  provider: ModelOptionProvider
}

/** What the cursor is on, by identity rather than row number. */
export interface PickerCursor {
  modelFilter: string
  modelId: string
  providerFilter: string
  providerSlug: string
}

export function pickerProviderRows(providers: ModelOptionProvider[]): ProviderRow[] {
  const names = providerDisplayNames(providers)

  return providers.map((p, i) => ({ provider: p, name: names[i] ?? p.name ?? p.slug }))
}

/** The provider rows on screen: every row, or on the provider stage the fuzzy matches for `filter`
 *  (name + slug + model ids, so the name/provider pairing survives ranking). */
export function filterProviderRows(rows: ProviderRow[], filter: string): ProviderRow[] {
  if (!filter.trim()) {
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
export function filterModelRows(models: string[], filter: string): string[] {
  if (!filter.trim()) {
    return models
  }

  return fuzzyRank(models, filter, modelSearchText).map(r => r.item)
}

/** Indices in the filtered replacement list, or -1 for a provider or model that disappeared. */
export function reanchorCursor(next: ModelOptionProvider[], at: PickerCursor) {
  const rows = filterProviderRows(pickerProviderRows(next), at.providerFilter)
  const providerIdx = rows.findIndex(row => row.provider.slug === at.providerSlug)
  const models = filterModelRows(rows[providerIdx]?.provider.models ?? [], at.modelFilter)

  return { modelIdx: models.indexOf(at.modelId), providerIdx }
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

function modelOptionsParams(sessionId: string | null, refresh = false): ModelOptionsParams {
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

interface ModelOptionsRequest {
  gw: GatewayClient
  sessionId: string | null
  initialRefresh: boolean
  blocked: boolean
  apply: (result: ModelOptionsResult, opening: boolean) => void
}

/** Opening and event reads share a generation. A key save or disconnect supersedes
 *  older replies so they cannot undo a local provider change. */
export function useModelOptions({ gw, sessionId, initialRefresh, blocked, apply }: ModelOptionsRequest) {
  const [loading, setLoading] = useState(true)
  const [err, setErr] = useState('')
  const generation = useRef(0)
  const dirty = useRef(false)
  const supersede = useCallback(() => {
    generation.current++
  }, [])
  const onReply = useEffectEvent((data: ModelOptionsResult, opening: boolean) => {
    if (!opening && blocked) {
      return
    }
    if (!opening) {
      dirty.current = false
    }
    setErr('')
    apply(data, opening)
  })
  const load = useEffectEvent(async (opening: boolean) => {
    const asked = ++generation.current
    const result = await gw
      .request<ModelOptionsResult>('model.options', modelOptionsParams(sessionId, opening && initialRefresh))
      .then(
        raw => ({ data: asRpcResult<ModelOptionsResult>(raw) }),
        error => ({ error: rpcErrorMessage(error) })
      )

    if (asked !== generation.current) {
      return
    }
    if (opening) {
      setLoading(false)
    }
    if ('data' in result && result.data?.providers) {
      onReply(result.data, opening)
    } else if (opening) {
      setErr('error' in result ? result.error : messages().pickers.common.invalidResponse('model.options'))
    }
  })

  const refresh = useEffectEvent(() => {
    dirty.current = true
    if (!loading && !blocked) {
      void load(false)
    }
  })

  useEffect(() => {
    dirty.current = false
    setLoading(true)
    void load(true)
    const onEvent = (ev: AnyGatewayEvent) => {
      if (ev.type === 'model_catalog.changed') {
        refresh()
      }
    }

    gw.on('event', onEvent)
    return () => {
      supersede()
      gw.off('event', onEvent)
    }
  }, [gw, sessionId, initialRefresh, supersede])

  useEffect(() => {
    if (!loading && !blocked && dirty.current) {
      void load(false)
    }
  }, [loading, blocked])

  return { err, loading, supersede }
}
