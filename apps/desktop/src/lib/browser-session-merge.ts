import { LOCAL_CONNECTION_ID } from '@hermes/shared'

import type { DesktopRegistryConnection, HermesApiRequest } from '@/global'
import type { BrowserSavedConnections } from '@/lib/browser-saved-connections'
import { browserApi, type BrowserBootstrap } from '@/lib/browser-transport'

import {
  buildSidebarSessionSliceParams,
  isNotFoundApiError,
  mergePerConnectionSessionWindow,
  mergeProfileSessionWindow,
  tagRegistrySessionResponse,
  uncoveredRegistryConnections
} from '../../electron/profile-session-routing'

/** Bound background secondary gateway list reads so an offline or slow relay
 *  never blocks the primary sidebar render. Matches Electron's 10s budget. */
const RELAYED_SESSION_LIST_TIMEOUT_MS = 10_000

type SessionRecord = Record<string, unknown>

interface SessionSlicePayload extends Record<string, unknown> {
  errors?: unknown[]
  failed?: boolean
  profile_totals?: Record<string, number>
  profiles_failed?: unknown[]
  sessions?: unknown[]
  total?: number
  uncovered_connections?: string[]
}

interface SidebarPayload extends Record<string, unknown> {
  cron?: SessionSlicePayload
  errors?: unknown[]
  messaging?: SessionSlicePayload
  recents?: SessionSlicePayload
}

interface TaggedSliceSource {
  connectionId: string
  payload: SessionSlicePayload | undefined
  topErrors?: unknown[]
}

function rowsOf(payload: unknown): SessionRecord[] {
  const list = (payload as { sessions?: unknown } | null)?.sessions

  return Array.isArray(list) ? list.filter((row): row is SessionRecord => Boolean(row && typeof row === 'object')) : []
}

function rowTimestamp(row: SessionRecord, order: string): number {
  const raw =
    order === 'created'
      ? (row.started_at ?? row.last_active)
      : (row.last_active ?? row.started_at)

  return Number(raw) || 0
}

function sortSessionRows(rows: SessionRecord[], order: string): SessionRecord[] {
  return [...rows].sort((a, b) => rowTimestamp(b, order) - rowTimestamp(a, order))
}

function sumTotals(payloads: SessionSlicePayload[]): number {
  let sum = 0

  for (const payload of payloads) {
    const raw = Number(payload?.total)
    sum += Number.isFinite(raw) && raw >= 0 ? raw : rowsOf(payload).length
  }

  return sum
}

function mergeProfileTotals(payloads: SessionSlicePayload[]): Record<string, number> {
  const totals: Record<string, number> = {}

  for (const payload of payloads) {
    const map = payload?.profile_totals

    if (!map || typeof map !== 'object') {
      continue
    }

    for (const [profile, count] of Object.entries(map)) {
      const value = Number(count)

      if (Number.isFinite(value) && value >= 0) {
        totals[profile] = (totals[profile] ?? 0) + value
      }
    }
  }

  return totals
}

function sliceErrors(payload: { errors?: unknown } | null | undefined): unknown[] {
  return Array.isArray(payload?.errors) ? payload.errors : []
}

function sliceFailedProfiles(payload: SessionSlicePayload | null | undefined): string[] {
  if (!Array.isArray(payload?.profiles_failed)) {
    return []
  }

  return payload.profiles_failed.map(entry => String(entry ?? '').trim()).filter(Boolean)
}

function sliceHasFailure(payload: SessionSlicePayload | null | undefined, topErrors?: unknown[]): boolean {
  return (
    Boolean(payload?.failed) ||
    sliceErrors(payload).length > 0 ||
    sliceFailedProfiles(payload).length > 0 ||
    (Array.isArray(topErrors) && topErrors.length > 0)
  )
}

function mergeSlice(
  primarySource: TaggedSliceSource,
  secondarySources: TaggedSliceSource[],
  savedRemotes: DesktopRegistryConnection[],
  limit: number,
  order: string,
  options: { archivedOnly?: boolean; offset?: number } = {}
): SessionSlicePayload {
  const allSources = [primarySource, ...secondarySources]
  const answered = new Set<string>()

  for (const source of allSources) {
    if (!sliceHasFailure(source.payload, source.topErrors)) {
      answered.add(source.connectionId)
    }
  }

  const allPayloads = allSources
    .map(source => source.payload)
    .filter((slice): slice is SessionSlicePayload => Boolean(slice))
  const combined = sortSessionRows(allPayloads.flatMap(rowsOf), order)
  const offset = options.offset ?? 0
  const rows = options.archivedOnly ? combined.filter(row => Boolean(row.archived)) : combined
  const sessions = options.archivedOnly
    ? rows.slice(offset, offset + limit)
    : offset > 0
      ? mergeProfileSessionWindow(rows, offset, limit)
      : mergePerConnectionSessionWindow(rows, limit)
  const errors = allPayloads.flatMap(sliceErrors)
  const profilesFailed = [...new Set(allPayloads.flatMap(sliceFailedProfiles))]

  return {
    ...(primarySource.payload ?? {}),
    ...(errors.length > 0 ? { errors } : {}),
    ...(profilesFailed.length > 0 ? { profiles_failed: profilesFailed } : {}),
    profile_totals: mergeProfileTotals(allPayloads),
    sessions,
    total: sumTotals(allPayloads),
    uncovered_connections: uncoveredRegistryConnections(savedRemotes, answered)
  }
}

async function fetchRelayedSliceFallback(
  bootstrap: BrowserBootstrap,
  params: URLSearchParams,
  timeoutMs: number
): Promise<SessionSlicePayload> {
  try {
    return await browserApi<SessionSlicePayload>(bootstrap, {
      method: 'GET',
      passive: true,
      path: `/api/profiles/sessions?${params}`,
      timeoutMs
    })
  } catch (error) {
    if (!isNotFoundApiError(error)) {
      throw error
    }

    const legacy = new URLSearchParams(params)
    legacy.delete('profile')

    return browserApi<SessionSlicePayload>(bootstrap, {
      method: 'GET',
      passive: true,
      path: `/api/sessions?${legacy}`,
      timeoutMs
    })
  }
}

async function fetchSecondarySessions(
  bootstrap: BrowserBootstrap,
  path: string,
  pathname: string,
  searchParams: URLSearchParams,
  timeoutMs: number
): Promise<unknown> {
  // Never forward the serving tab's ambient `profile` onto another gateway's
  // all-profiles list, and always mark secondary fan-out `passive: true` so
  // sleeping Hermes Cloud machines stay asleep (409 -> uncovered_connections).
  try {
    return await browserApi(bootstrap, {
      method: 'GET',
      passive: true,
      path,
      timeoutMs
    })
  } catch (error) {
    if (!isNotFoundApiError(error)) {
      throw error
    }

    if (pathname === '/api/profiles/sessions/sidebar') {
      const slices = buildSidebarSessionSliceParams(searchParams)
      const [recents, cron, messaging] = await Promise.all([
        fetchRelayedSliceFallback(bootstrap, slices.recents, timeoutMs),
        fetchRelayedSliceFallback(bootstrap, slices.cron, timeoutMs),
        fetchRelayedSliceFallback(bootstrap, slices.messaging, timeoutMs)
      ])

      return { cron, errors: [], messaging, recents }
    }

    const legacy = new URLSearchParams(searchParams)
    legacy.delete('profile')

    return browserApi(bootstrap, {
      method: 'GET',
      passive: true,
      path: `/api/sessions?${legacy}`,
      timeoutMs
    })
  }
}

/**
 * Webapp parity with Electron's `interceptSessionRequestForRemote`: merge
 * `/api/profiles/sessions/sidebar` and `/api/profiles/sessions` (all-profiles)
 * across the active gateway and every saved remote gateway so remote-only
 * profile cards populate at rest while "This device" is primary.
 *
 * Secondary reads always carry `passive: true` (`X-Hermes-Background: 1`) so
 * sleeping Cloud machines return 409 without waking, and unreachable gateways
 * degrade into `uncovered_connections` rather than failing the sidebar load.
 */
export async function fetchMergedBrowserSessions<T>(
  request: HermesApiRequest,
  relays: BrowserSavedConnections,
  bootstrapFor: (connectionId: string) => BrowserBootstrap
): Promise<T> {
  const owner = request.connectionId || LOCAL_CONNECTION_ID
  const savedRemotes: DesktopRegistryConnection[] =
    relays.cachedGateways() ?? (await relays.gateways().catch(() => []))

  if (savedRemotes.length === 0) {
    const response = await browserApi<T>(bootstrapFor(owner), request)

    return tagRegistrySessionResponse(request.path, response, owner) as T
  }

  const parsed = new URL(request.path, 'http://webapp.local')
  const timeoutMs = Math.min(request.timeoutMs ?? RELAYED_SESSION_LIST_TIMEOUT_MS, RELAYED_SESSION_LIST_TIMEOUT_MS)
  const secondaryIds = [
    ...(owner !== LOCAL_CONNECTION_ID ? [LOCAL_CONNECTION_ID] : []),
    ...savedRemotes.map(row => row.id).filter(id => id !== owner)
  ]

  // Kick off secondaries before the owning request in the same tick so every
  // gateway runs concurrently while the owning request stays last in fetch order.
  const secondaryPromises = secondaryIds.map(async connectionId => {
    try {
      const raw = await fetchSecondarySessions(
        bootstrapFor(connectionId),
        request.path,
        parsed.pathname,
        parsed.searchParams,
        timeoutMs
      )

      return {
        connectionId,
        ok: true as const,
        response: tagRegistrySessionResponse(request.path, raw, connectionId)
      }
    } catch {
      return { connectionId, ok: false as const, response: null }
    }
  })

  const primaryPromise = browserApi(bootstrapFor(owner), request).then(raw =>
    tagRegistrySessionResponse(request.path, raw, owner)
  )

  const [primaryResponse, secondaryResults] = await Promise.all([primaryPromise, Promise.all(secondaryPromises)])
  const okSecondaries = secondaryResults.filter(
    (result): result is { connectionId: string; ok: true; response: unknown } => result.ok
  )

  if (parsed.pathname === '/api/profiles/sessions/sidebar') {
    const primary = (primaryResponse ?? {}) as SidebarPayload
    const primaryErrors = sliceErrors(primary)
    const secondaryPayloads = okSecondaries.map(entry => ({
      connectionId: entry.connectionId,
      payload: (entry.response ?? {}) as SidebarPayload
    }))
    const mergedTopErrors = [...primaryErrors, ...secondaryPayloads.flatMap(entry => sliceErrors(entry.payload))]
    const recentsLimit = Math.max(1, Number(parsed.searchParams.get('recents_limit')) || 50)
    const cronLimit = Math.max(1, Number(parsed.searchParams.get('cron_limit')) || 50)
    const messagingLimit = Math.max(1, Number(parsed.searchParams.get('messaging_limit')) || 100)

    const sliceSources = (key: 'cron' | 'messaging' | 'recents') => ({
      primary: { connectionId: owner, payload: primary[key], topErrors: primaryErrors },
      secondaries: secondaryPayloads.map(entry => ({
        connectionId: entry.connectionId,
        payload: entry.payload[key],
        topErrors: sliceErrors(entry.payload)
      }))
    })

    const cronSources = sliceSources('cron')
    const messagingSources = sliceSources('messaging')
    const recentsSources = sliceSources('recents')

    return {
      ...primary,
      cron: mergeSlice(cronSources.primary, cronSources.secondaries, savedRemotes, cronLimit, 'recent'),
      errors: mergedTopErrors,
      messaging: mergeSlice(
        messagingSources.primary,
        messagingSources.secondaries,
        savedRemotes,
        messagingLimit,
        'recent'
      ),
      recents: mergeSlice(recentsSources.primary, recentsSources.secondaries, savedRemotes, recentsLimit, 'recent')
    } as T
  }

  const limit = Math.max(1, Number(parsed.searchParams.get('limit')) || 20)
  const offset = Math.max(0, Number(parsed.searchParams.get('offset')) || 0)
  const order = (parsed.searchParams.get('order') || 'recent').trim() || 'recent'
  const archivedOnly = (parsed.searchParams.get('archived') || '').trim() === 'only'

  return mergeSlice(
    { connectionId: owner, payload: (primaryResponse ?? {}) as SessionSlicePayload },
    okSecondaries.map(entry => ({
      connectionId: entry.connectionId,
      payload: (entry.response ?? {}) as SessionSlicePayload
    })),
    savedRemotes,
    limit,
    order,
    { archivedOnly, offset }
  ) as T
}
