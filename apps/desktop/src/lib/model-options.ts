import type { ModelCapabilities, ModelOptionProvider, ModelOptionsResult } from '@hermes/shared'
import type { QueryFunctionContext } from '@tanstack/react-query'

import { getGlobalModelOptions, type HermesGateway } from '@/hermes'
import { contextPickBase } from '@/lib/context-variant'
import { queryClient } from '@/lib/query-client'

type CatalogProviderIdentity = Partial<Pick<ModelOptionProvider, 'aliases' | 'name'>> &
  Pick<ModelOptionProvider, 'slug'>

/** True when `currentProvider` is this catalog row — slug, display name, or
 *  a custom-provider alias (`custom:<key>` vs the bare config key, #87035). */
export function catalogProviderMatches(provider: CatalogProviderIdentity, currentProvider: string): boolean {
  if (!currentProvider) {
    return false
  }

  return (
    provider.slug === currentProvider ||
    provider.name === currentProvider ||
    (provider.aliases?.includes(currentProvider) ?? false)
  )
}

/** Whether the backend offers GPT-6.3 Astra Persistent reasoning for `model` on this catalog row
 *  (`capabilities.persistent_reasoning`, the only signal; never inferred from the slug). A `-900k`
 *  pick the row lists answers for itself; one it does not list falls back to its base model. */
export function persistentReasoningOffered(
  capabilities: Readonly<Record<string, ModelCapabilities>> | null | undefined,
  model: string | null | undefined
): boolean {
  const id = (model ?? '').trim()

  if (!id || !capabilities) {
    return false
  }

  const own = capabilities[id]

  if (own) {
    return own.persistent_reasoning === true
  }

  const base = contextPickBase(id)

  return base ? capabilities[base]?.persistent_reasoning === true : false
}

/** The picker's provider order on every surface: Nous Portal first when the catalog has it, then
 *  alphabetical by name. Stable across switches (the backend floats the CURRENT provider first). */
export function compareCatalogProviders(
  a: Pick<ModelOptionProvider, 'name' | 'slug'>,
  b: Pick<ModelOptionProvider, 'name' | 'slug'>
): number {
  return Number(b.slug === 'nous') - Number(a.slug === 'nous') || a.name.localeCompare(b.name)
}

/** A row connected by pasting a key: the onboarding key catalog's rule (no auth type, or `api_key`). */
export function connectsWithApiKey(row: Pick<ModelOptionProvider, 'auth_type'>): boolean {
  return !row.auth_type || row.auth_type === 'api_key'
}

/** A row the Providers connect flow can set up itself: a pasted key or a sign-in (`oauth_*`). Cloud
 *  SDK or ambient credentials (`aws_sdk`, `vertex`), local and external-process providers are set
 *  up outside it, so their rows cannot say whether anything is missing. */
export function connectableInProviders(row: Pick<ModelOptionProvider, 'auth_type'>): boolean {
  return !!row.auth_type && (connectsWithApiKey(row) || row.auth_type.startsWith('oauth'))
}

/** The catalog row for `currentProvider`, matched the same way as
 *  `catalogProviderMatches` (so a saved `custom:<key>` finds its row). */
export function findCatalogProvider<T extends CatalogProviderIdentity>(
  providers: readonly T[],
  currentProvider: string
): T | undefined {
  return providers.find(row => catalogProviderMatches(row, currentProvider))
}

/** The catalog's option support for the current pick, or undefined while the
 *  catalog is loading / doesn't say. Callers treat undefined as "assume
 *  reasoning" so controls never flicker away during the fetch. */
export function currentModelCapabilities(
  options: ModelOptionsResult | null | undefined,
  provider: string,
  model: string
): ModelCapabilities | undefined {
  return findCatalogProvider(options?.providers ?? [], provider)?.capabilities?.[model]
}

/** The current model's declared effort levels (`capabilities.reasoning_efforts`, #164122) from
 *  the owner's cached `model.options` catalog — this session's query, else the same owner's
 *  `global` one, never another profile's or connection's — for callers outside the menu's React
 *  tree (the reasoning step shortcut). undefined = none known. */
export function cachedDeclaredEffortLevels(
  owner: { ownerConnectionId?: null | string; profile: null | string | undefined; sessionId?: null | string },
  provider: string,
  model: string
): readonly string[] | undefined {
  const keys = [
    modelOptionsQueryKey(owner.profile, owner.sessionId, owner.ownerConnectionId),
    modelOptionsQueryKey(owner.profile, null, owner.ownerConnectionId)
  ]

  for (const key of keys) {
    const caps = currentModelCapabilities(queryClient.getQueryData<ModelOptionsResult>(key), provider, model)

    if (caps) {
      return caps.reasoning_efforts ?? undefined
    }
  }

  return undefined
}

// A picked (provider, model) pair is never retargeted from catalog membership.
// Picker rows are hints (discovered / curated / capped lists); a custom endpoint
// or a newer release legitimately serves ids the row lacks, and the backend
// soft-accepts them. Diffing the pick against the catalog silently swapped
// `deepseek-v4.1-flash` for the row's `-0731` sibling. The only authority on a
// pick's validity is the gateway's switch result.

/** The single, deliberate exception to the sticky-pick rule above: the virtual
 *  `moa` provider. Its catalog row vanishes entirely once no MoA preset is
 *  enabled (`hermes_cli/inventory.py` filters it out of explicit-only
 *  catalogs), so a persisted manual pick pointing at it leaves the composer
 *  pill reading `Model · moa: default` forever (#90244). For this one provider
 *  — and only with a populated catalog in hand — row absence is authoritative:
 *  the pick reseeds from the profile default. Every other provider keeps the
 *  sticky behavior; an unloaded/empty catalog never clobbers anything. */
export function moaPickRemoved(
  options: { providers?: ModelOptionProvider[] | null } | null | undefined,
  provider: string,
  model: string
): boolean {
  if (!model.trim() || provider.trim().toLowerCase() !== 'moa') {
    return false
  }

  const providers = options?.providers

  if (!providers || providers.length === 0) {
    return false
  }

  const row = providers.find(p => (p.slug || p.name || '').toLowerCase() === 'moa')

  return !(row?.models ?? []).includes(model)
}

/** A bare provider slug is the pre-migration spelling of a custom entry. The
 *  catalog aliases `custom:<key>` with the bare config key (#87035), so a pick
 *  still carrying `nvidia` and a profile default of `custom:nvidia` name the
 *  SAME endpoint — the pick's spelling is simply stale, not a distinct choice.
 *  Shipping the bare slug resolves the NATIVE provider instead of the custom
 *  entry, silently dropping the entry's `extra_body` (e.g.
 *  `thinking: {type: adaptive}`) that the user configured (#81922).
 *
 *  Only a bare slug can be superseded: a pick that already names a provider
 *  class (`custom:<other>`, `moa`, `openai-codex`) is a different endpoint and
 *  keeps the sticky behavior. The bare slug must be the default's own key, so
 *  an unrelated manual pick (`anthropic` while the default is `custom:nvidia`)
 *  is never clobbered. */
export function customDefaultSupersedesPick(pickProvider: string, defaultProvider: string): boolean {
  const pick = (pickProvider || '').trim().toLowerCase()
  const fallback = (defaultProvider || '').trim().toLowerCase()

  if (!pick || pick === fallback || !fallback.startsWith('custom:')) {
    return false
  }

  const key = fallback.slice('custom:'.length).trim()

  return key.length > 0 && pick === key
}

// A pricing poll or remount can start a new read even after the original fetch was cancelled.
// Keep the exact query's optimistic selection until the owning switch settles.
const pendingCatalogs = new WeakSet<object>()
const queuedCatalogs = new WeakMap<object, { model: string; provider: string; after?: number }>()

// A deferred receipt confirms the queue, not the active inference route.
function catalogHeld(query: object) {
  return pendingCatalogs.has(query) || queuedCatalogs.has(query)
}

let catalogGeneration = 0

export function queueCatalogPick(query: object | undefined, pick?: { model: string; provider: string }, after?: number) {
  if (!query) {
    return
  }
  catalogGeneration += 1
  if (pick) {
    queuedCatalogs.set(query, { model: pick.model, provider: pick.provider, after })
  } else {
    queuedCatalogs.delete(query)
  }
}

export function releaseCatalogPick(query: object | undefined, model: unknown, provider?: unknown, revision?: number) {
  if (!query) {
    return false
  }
  const queued = queuedCatalogs.get(query)
  if (!queued || queued.model !== model || (provider && queued.provider !== provider)) {
    return false
  }
  // A deferred receipt reports the current revision, not the future commit.
  if (revision !== undefined && queued.after !== undefined && revision <= queued.after) {
    return false
  }
  const deleted = queuedCatalogs.delete(query)
  if (deleted) {
    catalogGeneration += 1
  }
  return deleted
}

export function markCatalogPending(query: object | undefined, pending: boolean) {
  if (query) {
    catalogGeneration += 1
    if (pending) {
      pendingCatalogs.add(query)
    } else {
      pendingCatalogs.delete(query)
    }
  }
}

export interface ModelOptionsRequest {
  catalog?: Pick<QueryFunctionContext, 'client' | 'queryKey'>
  pickerUsage?: boolean
  /** When false, include ambient/unconfigured providers (onboarding/setup
   *  surfaces). Chat pickers default to true so only explicitly configured
   *  providers are listed (#56974). */
  explicitOnly?: boolean
  gateway?: HermesGateway
  /** Owner-routed RPC. When set, catalog reads hit this dispatcher instead of
   *  `gateway.request` — a tile's model menu must not query the ambient
   *  chrome socket (#93892). */
  request?: <T>(method: string, params?: Record<string, unknown>) => Promise<T>
  /** Profile for the REST recovery path. Must match the catalog owner so a
   *  secondary tile does not fall back to the launch profile's models. */
  profile?: null | string
  refresh?: boolean
  sessionId?: null | string
}

/** Provider setup needs the Desktop route alias, not the gateway's resolved catalog profile. */
export function modelSetupOwner(connectionId: null | string | undefined, catalogProfile: string, setupProfile?: string) {
  return { connectionId, profile: setupProfile ?? catalogProfile }
}

export function modelOptionsQueryKey(
  profile: null | string | undefined,
  sessionId?: null | string,
  ownerConnectionId?: null | string
) {
  const profileKey = (profile ?? '').trim() || 'default'
  const ownerKey = (ownerConnectionId ?? '').trim()

  return ['model-options', profileKey, sessionId || 'global', ...(ownerKey ? ['owner', ownerKey] : [])] as const
}

function hasPickerRows(options: ModelOptionsResult | null | undefined): boolean {
  return options?.providers?.some(provider => provider.reauth_required === true || (provider.models?.length ?? 0) > 0) ?? false
}

function restModelOptions(
  explicitOnly: boolean,
  refresh: boolean,
  pickerUsage: boolean,
  profile?: null | string
): Promise<ModelOptionsResult> {
  const opts = { explicitOnly, ...(pickerUsage ? { pickerUsage } : {}), ...(refresh ? { refresh: true } : {}) }
  const profileKey = (profile ?? '').trim()

  return profileKey ? getGlobalModelOptions(opts, profileKey) : getGlobalModelOptions(opts)
}

function modelOptionsParams({ explicitOnly, pickerUsage, profile, refresh, request, sessionId }: ModelOptionsRequest) {
  const params: Record<string, unknown> = {}

  if (sessionId) {
    params.session_id = sessionId
  }

  if (pickerUsage) {
    params.picker_usage = true
  }

  if (refresh) {
    params.refresh = true
  }

  if (explicitOnly) {
    params.explicit_only = true
  }

  const profileKey = (profile ?? '').trim()

  // An owner-routed session read is scoped by its session_id. The backend lets
  // an explicit `profile` override that, and callers hand in the window's
  // ambient profile, so sending it built the launch profile's catalog; the
  // router adds the owner's own profile where its socket needs one.
  if (profileKey && !(request && sessionId)) {
    params.profile = profileKey
  }

  return params
}

/** A profile catalog or optimistic model pick can supply choices, never session-owned quotas. */
export function withoutRouteUsage(providers: ModelOptionProvider[]): ModelOptionProvider[] {
  return providers.map(({ usage: _usage, plan_usage: _planUsage, ...row }) => row)
}

// Coalesce concurrent identical non-refresh model.options reads targeting the
// same gateway/dispatcher object so surfaces whose query keys momentarily
// differ (e.g. during owner hydration) share a single RPC. Tagged with
// `catalogGeneration` and bypassed when the caller's query is invalidated so a
// post-switch/post-rejection refetch never joins a stale in-flight read.
const inFlightModelOptions = new WeakMap<
  object,
  Map<string, { gen: number; promise: Promise<ModelOptionsResult> }>
>()

export async function requestModelOptions(req: ModelOptionsRequest): Promise<ModelOptionsResult> {
  const { catalog, explicitOnly = true, gateway, pickerUsage = false, profile, refresh = false, request, sessionId } = req
  const catalogQuery = catalog
    ? catalog.client.getQueryCache().find<ModelOptionsResult>({ queryKey: catalog.queryKey, exact: true })
    : undefined
  if (catalogQuery?.state.data && catalogHeld(catalogQuery)) {
    return catalogQuery.state.data
  }
  const dispatchTarget = request ?? gateway
  if (dispatchTarget && !refresh) {
    const params = modelOptionsParams({ explicitOnly, pickerUsage, profile, refresh, request, sessionId })
    const key = JSON.stringify(params)
    const gen = catalogGeneration
    const bypassCoalesce = Boolean(catalogQuery?.state.isInvalidated)
    let bucket = inFlightModelOptions.get(dispatchTarget)
    const existing = !bypassCoalesce ? bucket?.get(key) : undefined
    if (existing && existing.gen === gen) {
      return existing.promise
    }
    if (!bucket) {
      bucket = new Map()
      inFlightModelOptions.set(dispatchTarget, bucket)
    }
    const promise = executeModelOptionsRequest(req, params).finally(() => {
      if (bucket?.get(key)?.promise === promise) {
        bucket.delete(key)
      }
    })
    bucket.set(key, { gen, promise })
    return promise
  }
  return executeModelOptionsRequest(
    req,
    modelOptionsParams({ explicitOnly, pickerUsage, profile, refresh, request, sessionId })
  )
}

async function executeModelOptionsRequest(
  {
    explicitOnly = true,
    gateway,
    pickerUsage = false,
    profile,
    refresh = false,
    request,
    sessionId
  }: ModelOptionsRequest,
  params: Record<string, unknown>
): Promise<ModelOptionsResult> {
  const dispatch = request ?? (gateway ? gateway.request.bind(gateway) : null)

  if (dispatch) {

    let gatewayError: unknown
    let gatewayOptions: ModelOptionsResult | undefined

    try {
      gatewayOptions = await dispatch<ModelOptionsResult>('model.options', params)
    } catch (error) {
      gatewayError = error
    }

    if (gatewayOptions && (pickerUsage || hasPickerRows(gatewayOptions))) {
      return gatewayOptions
    }

    // An owner-routed dispatcher can name a different registry connection than
    // the ambient REST client. Never recover that request through ambient REST:
    // profile names are not unique across sources, so doing so can cache B's
    // catalog under A's tile. Ambient gateway requests retain the compatibility
    // recovery used by older backends with incomplete model.options responses.
    if (!request && !pickerUsage) {
      try {
        const restOptions = await restModelOptions(explicitOnly, refresh, pickerUsage, profile)

        if (hasPickerRows(restOptions)) {
          return {
            ...restOptions,
            ...(sessionId ? { providers: withoutRouteUsage(restOptions.providers) } : {}),
            ...(gatewayOptions?.provider ? { provider: gatewayOptions.provider } : {}),
            ...(gatewayOptions?.model ? { model: gatewayOptions.model } : {})
          }
        }
      } catch {
        // Preserve the gateway result (or its original error) when the recovery
        // path is unavailable.
      }
    }

    if (gatewayOptions) {
      return gatewayOptions
    }

    throw gatewayError
  }

  const options = await restModelOptions(explicitOnly, refresh, pickerUsage, profile)

  return sessionId ? { ...options, providers: withoutRouteUsage(options.providers) } : options
}