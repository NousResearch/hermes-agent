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
/** Backend FastAPI page cap for `/api/profiles/sessions` (`le=500`). */
const AGGREGATE_SESSION_PAGE_LIMIT = 500
/** Backend FastAPI page cap for legacy `/api/sessions` (`le=100`). */
const LEGACY_SESSION_PAGE_LIMIT = 100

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

async function fetchLegacySessionsPrefix(
  bootstrap: BrowserBootstrap,
  searchParams: URLSearchParams,
  timeoutMs: number
): Promise<SessionSlicePayload> {
  const legacy = new URLSearchParams(searchParams)
  legacy.delete('profile')
  const limit = Math.max(1, Number(legacy.get('limit')) || 20)
  const offset = Math.max(0, Number(legacy.get('offset')) || 0)
  const prefixLimit = offset + limit

  if (offset === 0 && limit <= LEGACY_SESSION_PAGE_LIMIT) {
    return browserApi<SessionSlicePayload>(bootstrap, {
      method: 'GET',
      passive: true,
      path: `/api/sessions?${legacy}`,
      timeoutMs
    })
  }

  return fetchPagedSessionPrefix('/api/sessions', legacy, prefixLimit, LEGACY_SESSION_PAGE_LIMIT, pagePath =>
    browserApi<SessionSlicePayload>(bootstrap, {
      method: 'GET',
      passive: true,
      path: pagePath,
      timeoutMs
    })
  )
}

async function fetchRelayedSliceFallback(
  bootstrap: BrowserBootstrap,
  params: URLSearchParams,
  timeoutMs: number
): Promise<SessionSlicePayload> {
  try {
    return (await fetchGatewayAggregatePage(
      bootstrap,
      { method: 'GET', path: `/api/profiles/sessions?${params}` },
      '/api/profiles/sessions',
      params,
      { passive: true, timeoutMs }
    )) as SessionSlicePayload
  } catch (error) {
    if (!isNotFoundApiError(error)) {
      throw error
    }

    return fetchLegacySessionsPrefix(bootstrap, params, timeoutMs)
  }
}

function rowIdentityKey(row: SessionRecord): string | null {
  const id = typeof row.id === 'string' ? row.id.trim() : ''

  if (!id) {
    return null
  }

  const profile = typeof row.profile === 'string' ? row.profile.trim() : ''

  return `${profile}\0${id}`
}

function nonNegativeTotal(payload: SessionSlicePayload | null | undefined): number | null {
  const raw = payload?.total

  if (typeof raw !== 'number' || !Number.isFinite(raw) || raw < 0) {
    return null
  }

  return Math.floor(raw)
}

function appendPagedRows(
  pageRows: SessionRecord[],
  windowedCount: number,
  sessions: SessionRecord[],
  backfilled: SessionRecord[],
  seenIds: Set<string>,
  backfilledIds: Set<string>
): void {
  for (const row of pageRows.slice(0, windowedCount)) {
    const id = rowIdentityKey(row)

    if (id && seenIds.has(id)) {
      continue
    }

    if (id) {
      seenIds.add(id)
      backfilledIds.delete(id)
    }

    sessions.push(row)
  }

  for (const row of pageRows.slice(windowedCount)) {
    const id = rowIdentityKey(row)

    if (id && (seenIds.has(id) || backfilledIds.has(id))) {
      continue
    }

    if (id) {
      backfilledIds.add(id)
    }

    backfilled.push(row)
  }
}

/** Read a gateway's prefix `[0, prefixLimit)` in chunks no larger than
 *  `pageCap`, deduplicating rows while preserving pinned backfill across pages
 *  so merged multi-gateway pagination applies `offset` exactly once. */
async function fetchPagedSessionPrefix(
  basePath: string,
  searchParams: URLSearchParams,
  prefixLimit: number,
  pageCap: number,
  fetchPage: (path: string) => Promise<SessionSlicePayload>
): Promise<SessionSlicePayload> {
  const sessions: SessionRecord[] = []
  const backfilled: SessionRecord[] = []
  const seenIds = new Set<string>()
  const backfilledIds = new Set<string>()
  const collectedErrors: unknown[] = []
  const collectedFailedProfiles = new Set<string>()
  let first: SessionSlicePayload | undefined
  let anyFailed = false
  let pageOffset = 0
  let targetOffset = Math.max(1, prefixLimit)

  while (pageOffset < targetOffset) {
    const pageLimit = Math.min(pageCap, targetOffset - pageOffset)
    const pageParams = new URLSearchParams(searchParams)
    pageParams.set('limit', String(pageLimit))
    pageParams.set('offset', String(pageOffset))

    const page = await fetchPage(`${basePath}?${pageParams}`)
    first ??= page
    anyFailed ||= Boolean(page?.failed)
    collectedErrors.push(...sliceErrors(page))

    for (const profile of sliceFailedProfiles(page)) {
      collectedFailedProfiles.add(profile)
    }

    const pageRows = rowsOf(page)
    const total = nonNegativeTotal(page)
    const windowedCount =
      total !== null ? Math.min(pageLimit, Math.max(0, total - pageOffset)) : Math.min(pageLimit, pageRows.length)

    appendPagedRows(pageRows, windowedCount, sessions, backfilled, seenIds, backfilledIds)

    if (total !== null) {
      targetOffset = Math.min(targetOffset, total)
    } else if (pageRows.length < pageLimit) {
      break
    }

    if (pageRows.length === 0) {
      break
    }

    pageOffset += pageLimit
  }

  for (const row of backfilled) {
    const id = rowIdentityKey(row)

    if (id && seenIds.has(id)) {
      continue
    }

    if (id) {
      seenIds.add(id)
    }

    sessions.push(row)
  }

  return {
    ...(first ?? {}),
    ...(anyFailed ? { failed: true } : {}),
    ...(collectedErrors.length > 0 ? { errors: collectedErrors } : {}),
    ...(collectedFailedProfiles.size > 0 ? { profiles_failed: [...collectedFailedProfiles] } : {}),
    sessions
  }
}

async function fetchGatewayAggregatePage(
  bootstrap: BrowserBootstrap,
  request: HermesApiRequest,
  pathname: string,
  searchParams: URLSearchParams,
  options: { passive: boolean; timeoutMs?: number }
): Promise<unknown> {
  const limit = Math.max(1, Number(searchParams.get('limit')) || 20)
  const offset = Math.max(0, Number(searchParams.get('offset')) || 0)
  const needsPrefixPaging = pathname === '/api/profiles/sessions' && (offset > 0 || limit > AGGREGATE_SESSION_PAGE_LIMIT)

  if (!needsPrefixPaging) {
    return browserApi(bootstrap, {
      ...request,
      ...(options.passive ? { method: 'GET', passive: true, profile: undefined } : {}),
      ...(options.timeoutMs !== undefined ? { timeoutMs: options.timeoutMs } : {})
    })
  }

  return fetchPagedSessionPrefix(
    pathname,
    searchParams,
    offset + limit,
    AGGREGATE_SESSION_PAGE_LIMIT,
    pagePath =>
      browserApi<SessionSlicePayload>(bootstrap, {
        ...request,
        ...(options.passive ? { method: 'GET', passive: true, profile: undefined } : {}),
        path: pagePath,
        ...(options.timeoutMs !== undefined ? { timeoutMs: options.timeoutMs } : {})
      })
  )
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
    return await fetchGatewayAggregatePage(
      bootstrap,
      { method: 'GET', path },
      pathname,
      searchParams,
      { passive: true, timeoutMs }
    )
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

    return fetchLegacySessionsPrefix(bootstrap, searchParams, timeoutMs)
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

  const primaryPromise = fetchGatewayAggregatePage(
    bootstrapFor(owner),
    request,
    parsed.pathname,
    parsed.searchParams,
    { passive: false }
  ).then(raw => tagRegistrySessionResponse(request.path, raw, owner))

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
