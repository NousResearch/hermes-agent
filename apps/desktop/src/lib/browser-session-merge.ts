import { isAgentToolsOnlyConnection, LOCAL_CONNECTION_ID } from '@hermes/shared'

import type { DesktopRegistryConnection, HermesApiRequest } from '@/global'
import type { BrowserSavedConnections } from '@/lib/browser-saved-connections'
import { browserApi, type BrowserBootstrap } from '@/lib/browser-transport'

import { type ArchivedLoad, type ArchivedLoads, createArchivedLoads } from '../../electron/archived-load-memo'
import {
  buildSidebarSessionSliceParams,
  isNotFoundApiError,
  mergePerConnectionSessionWindow,
  mergeProfileSessionWindow,
  tagRegistrySessionResponse
} from '../../electron/profile-session-routing'

/** Bound background secondary gateway list reads so an offline or slow relay
 *  never blocks the primary sidebar render. Matches Electron's 10s budget. */
const RELAYED_SESSION_LIST_TIMEOUT_MS = 10_000
/** Backend FastAPI page cap for `/api/profiles/sessions` (`le=500`). */
const AGGREGATE_SESSION_PAGE_LIMIT = 500
/** Backend FastAPI page cap for legacy `/api/sessions` (`le=100`). */
const LEGACY_SESSION_PAGE_LIMIT = 100

/** #160495: an Archived load's pages re-read every gateway's prefix; through these loads each read
 *  is sent once per load. One per bridge; an older gateway's 404 is replayed within a load. */
export function createBrowserArchivedLoads(): ArchivedLoads {
  return createArchivedLoads(isNotFoundApiError)
}

/** One gateway's reads within an Archived load: `fetch`, unless the load already read `path`. */
type PageRead = <T>(path: string, fetch: () => Promise<T>) => Promise<T>

interface GatewayReadOptions {
  passive: boolean
  read?: PageRead
  singleGateway?: boolean
  timeoutMs?: number
}

type SessionRecord = Record<string, unknown>

interface SessionSlicePayload extends Record<string, unknown> {
  errors?: unknown[]
  failed?: boolean
  profile_totals?: Record<string, number>
  profiles_failed?: Record<string, { error?: string; failed?: boolean; retry?: boolean }>
  profiles_truncated?: Record<string, boolean>
  sessions?: unknown[]
  storage?: Record<string, unknown>
  total?: number
  uncovered_connections?: string[]
}

interface SidebarPayload extends Record<string, unknown> {
  cron?: SessionSlicePayload
  errors?: unknown[]
  messaging?: SessionSlicePayload
  recents?: SessionSlicePayload
  storage?: Record<string, unknown>
}

interface TaggedSliceSource {
  connectionId: string
  payload: SessionSlicePayload | undefined
  topErrors?: unknown[]
  unavailable?: boolean
}

function rowsOf(payload: unknown): SessionRecord[] {
  const list = (payload as { sessions?: unknown } | null)?.sessions

  return Array.isArray(list) ? list.filter((row): row is SessionRecord => Boolean(row && typeof row === 'object')) : []
}

function rowTimestamp(row: SessionRecord, order: string): number {
  const raw = order === 'created' ? (row.started_at ?? row.last_active) : (row.last_active ?? row.started_at)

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
  const map = payload?.profiles_failed

  if (!map || typeof map !== 'object' || Array.isArray(map)) {
    return []
  }

  return Object.keys(map)
    .map(name => name.trim())
    .filter(Boolean)
}

function errorProfileName(entry: unknown): string {
  if (!entry || typeof entry !== 'object') {
    return ''
  }

  return String((entry as { profile?: unknown }).profile ?? '').trim()
}

function isWholeScanError(entry: unknown): boolean {
  const profile = errorProfileName(entry)

  return !profile || profile === '*' || profile === 'all'
}

/** True when a gateway supplied NO authoritative slice (whole-slice `failed`
 *  or an unscoped/all-profiles error), so the entire gateway must be reported
 *  in `uncovered_connections`. Partial per-profile scan errors leave healthy
 *  sibling profiles covered and travel as connection-tagged errors. */
function isWholeSliceFailure(payload: SessionSlicePayload | null | undefined, topErrors?: unknown[]): boolean {
  if (payload?.failed) {
    return true
  }

  const allErrors = [...sliceErrors(payload), ...(Array.isArray(topErrors) ? topErrors : [])]

  return allErrors.some(isWholeScanError)
}

function stampSliceErrors(errors: unknown[], connectionId: string): unknown[] {
  return errors.map(entry => {
    if (!entry || typeof entry !== 'object') {
      return entry
    }

    const record = entry as Record<string, unknown>

    if (typeof record.connection_id === 'string' && record.connection_id.trim()) {
      return entry
    }

    return { ...record, connection_id: connectionId }
  })
}

function taggedPartialProfileErrors(source: TaggedSliceSource): unknown[] {
  const rawErrors = [...sliceErrors(source.payload), ...(Array.isArray(source.topErrors) ? source.topErrors : [])]
  const seenProfiles = new Set<string>()
  const merged: unknown[] = []

  for (const entry of stampSliceErrors(rawErrors, source.connectionId)) {
    const profile = errorProfileName(entry)

    if (profile) {
      if (seenProfiles.has(profile)) {
        continue
      }

      seenProfiles.add(profile)
    }

    merged.push(entry)
  }

  for (const profile of sliceFailedProfiles(source.payload)) {
    if (!seenProfiles.has(profile)) {
      seenProfiles.add(profile)
      merged.push({ connection_id: source.connectionId, error: 'failed', profile })
    }
  }

  return merged
}

function mergeSlice(
  primarySource: TaggedSliceSource,
  secondarySources: TaggedSliceSource[],
  expectedConnections: readonly string[],
  limit: number,
  order: string,
  options: { archivedOnly?: boolean; offset?: number } = {}
): SessionSlicePayload {
  const allSources = [primarySource, ...secondarySources]
  const answered = new Set<string>()
  const partialErrors: unknown[] = []

  for (const source of allSources) {
    if (source.unavailable || isWholeSliceFailure(source.payload, source.topErrors)) {
      continue
    }

    answered.add(source.connectionId)
    partialErrors.push(...taggedPartialProfileErrors(source))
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

  const primaryFailureErrors = isWholeSliceFailure(primarySource.payload, primarySource.topErrors)
    ? stampSliceErrors(sliceErrors(primarySource.payload), primarySource.connectionId)
    : []
  const mergedErrors = [...primaryFailureErrors, ...partialErrors]

  return {
    ...(primarySource.payload ?? {}),
    ...(mergedErrors.length > 0 ? { errors: mergedErrors } : {}),
    profile_totals: mergeProfileTotals(allPayloads),
    sessions,
    total: sumTotals(allPayloads),
    uncovered_connections: expectedConnections.filter(id => !answered.has(id))
  }
}

async function fetchLegacySessionsPrefix(
  bootstrap: BrowserBootstrap,
  request: HermesApiRequest,
  searchParams: URLSearchParams,
  options: GatewayReadOptions
): Promise<SessionSlicePayload> {
  const legacy = new URLSearchParams(searchParams)
  legacy.delete('profile')
  const limit = Math.max(1, Number(legacy.get('limit')) || 20)
  const offset = Math.max(0, Number(legacy.get('offset')) || 0)
  const startOffset = options.singleGateway ? offset : 0
  const prefixLimit = offset + limit
  const buildRequest = (pagePath: string): HermesApiRequest => ({
    ...request,
    ...(options.passive ? { method: 'GET', passive: true, profile: undefined } : {}),
    path: pagePath,
    ...(options.timeoutMs !== undefined ? { timeoutMs: options.timeoutMs } : {})
  })

  const fetchPage = (pagePath: string) => {
    const fetch = () => browserApi<SessionSlicePayload>(bootstrap, buildRequest(pagePath))

    return options.read ? options.read(pagePath, fetch) : fetch()
  }

  if ((offset === 0 || options.singleGateway) && limit <= LEGACY_SESSION_PAGE_LIMIT) {
    return fetchPage(`/api/sessions?${legacy}`)
  }

  return fetchPagedSessionPrefix(
    '/api/sessions',
    legacy,
    prefixLimit,
    LEGACY_SESSION_PAGE_LIMIT,
    fetchPage,
    startOffset
  )
}

async function fetchSliceFallback(
  bootstrap: BrowserBootstrap,
  request: HermesApiRequest,
  params: URLSearchParams,
  options: { passive: boolean; singleGateway?: boolean; timeoutMs?: number }
): Promise<SessionSlicePayload> {
  try {
    return (await fetchGatewayAggregatePage(
      bootstrap,
      { ...request, path: `/api/profiles/sessions?${params}` },
      '/api/profiles/sessions',
      params,
      options
    )) as SessionSlicePayload
  } catch (error) {
    if (!isNotFoundApiError(error)) {
      throw error
    }

    return fetchLegacySessionsPrefix(bootstrap, request, params, options)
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
  fetchPage: (path: string) => Promise<SessionSlicePayload>,
  initialOffset = 0
): Promise<SessionSlicePayload> {
  const sessions: SessionRecord[] = []
  const backfilled: SessionRecord[] = []
  const seenIds = new Set<string>()
  const backfilledIds = new Set<string>()
  const collectedErrors: unknown[] = []
  const collectedFailedProfiles: Record<string, { error?: string; failed?: boolean; retry?: boolean }> = {}
  let first: SessionSlicePayload | undefined
  let anyFailed = false
  let pageOffset = Math.max(0, initialOffset)
  let targetOffset = Math.max(pageOffset + 1, prefixLimit)

  while (pageOffset < targetOffset) {
    const pageLimit = Math.min(pageCap, targetOffset - pageOffset)
    const pageParams = new URLSearchParams(searchParams)
    pageParams.set('limit', String(pageLimit))
    pageParams.set('offset', String(pageOffset))

    const page = await fetchPage(`${basePath}?${pageParams}`)
    first ??= page
    anyFailed ||= Boolean(page?.failed)
    collectedErrors.push(...sliceErrors(page))

    if (page?.profiles_failed && typeof page.profiles_failed === 'object' && !Array.isArray(page.profiles_failed)) {
      Object.assign(collectedFailedProfiles, page.profiles_failed)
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
    ...(Object.keys(collectedFailedProfiles).length > 0 ? { profiles_failed: collectedFailedProfiles } : {}),
    sessions
  }
}

async function fetchGatewayAggregatePage(
  bootstrap: BrowserBootstrap,
  request: HermesApiRequest,
  pathname: string,
  searchParams: URLSearchParams,
  options: GatewayReadOptions
): Promise<unknown> {
  const limit = Math.max(1, Number(searchParams.get('limit')) || 20)
  const offset = Math.max(0, Number(searchParams.get('offset')) || 0)
  const needsPrefixPaging =
    pathname === '/api/profiles/sessions' &&
    ((!options.singleGateway && offset > 0) || limit > AGGREGATE_SESSION_PAGE_LIMIT)

  const fetchPage = <T>(path?: string) => {
    const fetch = () =>
      browserApi<T>(bootstrap, {
        ...request,
        ...(options.passive ? { method: 'GET', passive: true, profile: undefined } : {}),
        ...(path ? { path } : {}),
        ...(options.timeoutMs !== undefined ? { timeoutMs: options.timeoutMs } : {})
      })

    return options.read ? options.read(path ?? request.path, fetch) : fetch()
  }

  if (pathname === '/api/profiles/sessions/sidebar') {
    return deepenSidebarRecents(await fetchPage<SidebarPayload>(), searchParams, fetchPage<SessionSlicePayload>)
  }

  if (!needsPrefixPaging) {
    return fetchPage()
  }

  return fetchPagedSessionPrefix(
    pathname,
    searchParams,
    offset + limit,
    AGGREGATE_SESSION_PAGE_LIMIT,
    fetchPage<SessionSlicePayload>,
    options.singleGateway ? offset : 0
  )
}

const rowProfile = (row: SessionRecord) => (typeof row.profile === 'string' && row.profile.trim()) || 'default'

/** The batched sidebar reads at most `AGGREGATE_SESSION_PAGE_LIMIT` recents per profile and takes no
 *  offset, so a Load more past it got the capped page back and read it as the end of the profile's
 *  history. Each profile whose capped window came back full is re-read through the per-slice list,
 *  which pages by offset, to the requested depth; a profile whose deeper read fails keeps its capped
 *  rows and still reports more. */
async function deepenSidebarRecents(
  payload: SidebarPayload,
  searchParams: URLSearchParams,
  fetchPage: (path: string) => Promise<SessionSlicePayload>
): Promise<SidebarPayload> {
  const want = Number(searchParams.get('recents_limit')) || 0
  const recents = payload?.recents

  if (want <= AGGREGATE_SESSION_PAGE_LIMIT || !recents || !Array.isArray(recents.sessions)) {
    return payload
  }

  const truncated = recents.profiles_truncated ?? deriveProfilesTruncated(rowsOf(recents), AGGREGATE_SESSION_PAGE_LIMIT)
  const deeper = Object.keys(truncated).filter(profile => truncated[profile])

  if (deeper.length === 0) {
    return payload
  }

  const base = buildSidebarSessionSliceParams(searchParams).recents

  const reads = await Promise.all(
    deeper.map(async profile => {
      const params = new URLSearchParams(base)
      params.set('profile', profile)

      const page = await fetchPagedSessionPrefix(
        '/api/profiles/sessions',
        params,
        want,
        AGGREGATE_SESSION_PAGE_LIMIT,
        fetchPage
      ).catch(() => null)

      return { page: page && !page.failed && Array.isArray(page.sessions) ? page : null, profile }
    })
  )

  const read = new Map(reads.flatMap(entry => (entry.page ? [[entry.profile, rowsOf(entry.page)] as const] : [])))
  const kept = rowsOf(recents).filter(row => !read.has(rowProfile(row)))

  return {
    ...payload,
    recents: {
      ...recents,
      profiles_truncated: {
        ...truncated,
        ...Object.fromEntries([...read].map(([profile, rows]) => [profile, rows.length >= want]))
      },
      sessions: sortSessionRows([...kept, ...[...read.values()].flat()], 'recent')
    }
  }
}

function deriveProfilesTruncated(rows: SessionRecord[], cap: number): Record<string, boolean> {
  const counts = new Map<string, number>()

  for (const row of rows) {
    const key = (typeof row.profile === 'string' && row.profile.trim()) || 'default'
    counts.set(key, (counts.get(key) ?? 0) + 1)
  }

  return Object.fromEntries([...counts].map(([name, count]) => [name, count >= cap]))
}

function combineStorageMaps(
  slices: ReadonlyArray<SessionSlicePayload | null | undefined>
): Record<string, unknown> | undefined {
  const combined: Record<string, unknown> = {}

  for (const slice of slices) {
    if (slice?.storage && typeof slice.storage === 'object') {
      Object.assign(combined, slice.storage)
    }
  }

  return Object.keys(combined).length > 0 ? combined : undefined
}

async function fetchGatewaySessions(
  bootstrap: BrowserBootstrap,
  request: HermesApiRequest,
  pathname: string,
  searchParams: URLSearchParams,
  options: GatewayReadOptions
): Promise<unknown> {
  // Secondary reads strip the serving tab's ambient `profile` and always pass
  // `passive: true` so sleeping Hermes Cloud machines stay asleep (409 ->
  // uncovered_connections). Primary and secondary gateways both fall back on
  // 404 to per-slice `/api/profiles/sessions` and legacy `/api/sessions` (capped
  // at 100 rows per page) so an older primary never discards healthy secondaries.
  try {
    return await fetchGatewayAggregatePage(bootstrap, request, pathname, searchParams, options)
  } catch (error) {
    if (!isNotFoundApiError(error)) {
      throw error
    }

    if (pathname === '/api/profiles/sessions/sidebar') {
      const slices = buildSidebarSessionSliceParams(searchParams)
      const [recents, cron, messaging] = await Promise.all([
        fetchSliceFallback(bootstrap, request, slices.recents, options),
        fetchSliceFallback(bootstrap, request, slices.cron, options),
        fetchSliceFallback(bootstrap, request, slices.messaging, options)
      ])
      const recentsLimit = Math.max(1, Number(searchParams.get('recents_limit')) || 50)
      const recentsWithTruncated =
        recents.profiles_truncated || !Array.isArray(recents.sessions)
          ? recents
          : { ...recents, profiles_truncated: deriveProfilesTruncated(rowsOf(recents), recentsLimit) }
      const storage = combineStorageMaps([recents, cron, messaging])

      return {
        cron,
        errors: [],
        messaging,
        recents: recentsWithTruncated,
        ...(storage ? { storage } : {})
      }
    }

    return fetchLegacySessionsPrefix(bootstrap, request, searchParams, options)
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
function resolveSavedGatewaysBounded(
  relays: BrowserSavedConnections,
  timeoutMs: number
): Promise<DesktopRegistryConnection[]> {
  const cached = relays.cachedGateways()

  if (cached !== null) {
    return Promise.resolve(cached.filter(row => !isAgentToolsOnlyConnection(row)))
  }

  return new Promise(resolve => {
    const timer = setTimeout(() => resolve([]), timeoutMs)

    relays.gateways().then(
      rows => {
        clearTimeout(timer)
        resolve(rows.filter(row => !isAgentToolsOnlyConnection(row)))
      },
      () => {
        clearTimeout(timer)
        resolve([])
      }
    )
  })
}

function mergeSidebarGatewayResponses(
  owner: string,
  primaryResponse: unknown,
  primaryUnavailable: boolean,
  okSecondaries: Array<{ connectionId: string; response: unknown }>,
  expectedConnections: readonly string[],
  searchParams: URLSearchParams
): SidebarPayload {
  const primary = (primaryResponse ?? {}) as SidebarPayload
  const primaryErrors = stampSliceErrors(sliceErrors(primary), owner)
  const secondaryPayloads = okSecondaries.map(entry => ({
    connectionId: entry.connectionId,
    payload: (entry.response ?? {}) as SidebarPayload
  }))
  const recentsLimit = Math.max(1, Number(searchParams.get('recents_limit')) || 50)
  const cronLimit = Math.max(1, Number(searchParams.get('cron_limit')) || 50)
  const messagingLimit = Math.max(1, Number(searchParams.get('messaging_limit')) || 100)

  const sliceSources = (key: 'cron' | 'messaging' | 'recents') => ({
    primary: {
      connectionId: owner,
      payload: primary[key],
      topErrors: primaryErrors,
      unavailable: primaryUnavailable
    },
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
    cron: mergeSlice(cronSources.primary, cronSources.secondaries, expectedConnections, cronLimit, 'recent'),
    errors: primaryErrors,
    messaging: mergeSlice(
      messagingSources.primary,
      messagingSources.secondaries,
      expectedConnections,
      messagingLimit,
      'recent'
    ),
    recents: mergeSlice(recentsSources.primary, recentsSources.secondaries, expectedConnections, recentsLimit, 'recent')
  }
}

function sliceSingleGatewayResponse(response: unknown, pathname: string, searchParams: URLSearchParams): unknown {
  if (pathname !== '/api/profiles/sessions' || !response || typeof response !== 'object') {
    return response
  }

  const limit = Math.max(1, Number(searchParams.get('limit')) || 20)
  const offset = Math.max(0, Number(searchParams.get('offset')) || 0)

  if (offset === 0) {
    return response
  }

  const payload = response as SessionSlicePayload
  const order = (searchParams.get('order') || 'recent').trim() || 'recent'
  const archivedOnly = (searchParams.get('archived') || '').trim() === 'only'
  const sorted = sortSessionRows(rowsOf(payload), order)
  const rows = archivedOnly ? sorted.filter(row => Boolean(row.archived)) : sorted
  const sessions = archivedOnly ? rows.slice(offset, offset + limit) : mergeProfileSessionWindow(rows, offset, limit)

  return {
    ...payload,
    limit,
    offset,
    sessions
  }
}

function mergeFlatGatewayResponses(
  owner: string,
  primaryResponse: unknown,
  primaryUnavailable: boolean,
  okSecondaries: Array<{ connectionId: string; response: unknown }>,
  expectedConnections: readonly string[],
  searchParams: URLSearchParams
): SessionSlicePayload {
  const limit = Math.max(1, Number(searchParams.get('limit')) || 20)
  const offset = Math.max(0, Number(searchParams.get('offset')) || 0)
  const order = (searchParams.get('order') || 'recent').trim() || 'recent'
  const archivedOnly = (searchParams.get('archived') || '').trim() === 'only'

  return mergeSlice(
    {
      connectionId: owner,
      payload: (primaryResponse ?? {}) as SessionSlicePayload,
      unavailable: primaryUnavailable
    },
    okSecondaries.map(entry => ({
      connectionId: entry.connectionId,
      payload: (entry.response ?? {}) as SessionSlicePayload
    })),
    expectedConnections,
    limit,
    order,
    { archivedOnly, offset }
  )
}

async function fetchPinnedGatewaySessions<T>(
  owner: string,
  request: HermesApiRequest,
  parsed: URL,
  relays: BrowserSavedConnections,
  bootstrapFor: (connectionId: string) => BrowserBootstrap,
  timeoutMs: number
): Promise<T> {
  if (owner !== LOCAL_CONNECTION_ID && !relays.gateway(owner)) {
    await resolveSavedGatewaysBounded(relays, timeoutMs)
  }

  const raw = await fetchGatewaySessions(bootstrapFor(owner), request, parsed.pathname, parsed.searchParams, {
    passive: false,
    singleGateway: true
  })
  const tagged = tagRegistrySessionResponse(request.path, raw, owner)

  if (
    parsed.pathname === '/api/profiles/sessions' &&
    (parsed.searchParams.get('archived') || '').trim() === 'only' &&
    tagged &&
    typeof tagged === 'object'
  ) {
    const payload = tagged as SessionSlicePayload

    return {
      ...payload,
      sessions: rowsOf(payload).filter(row => Boolean(row.archived))
    } as T
  }

  return tagged as T
}

/** Each gateway's reads for one list request: through its Archived load, keyed by the
 *  connection and the relay path that reaches it, or plain reads off an Archived load. */
function archivedGatewayReads(
  request: HermesApiRequest,
  parsed: URL,
  bootstrapFor: (connectionId: string) => BrowserBootstrap,
  options: MergedSessionsOptions = {}
): (connectionId: string) => PageRead | undefined {
  const { archivedLoads } = options
  // The transport appends the request's profile to every read, so it is part of the load.
  const scope = `${request.connectionId || LOCAL_CONNECTION_ID}\0${request.profile ?? ''}`
  archivedLoads?.notePage(request.path, scope)
  const load: ArchivedLoad | null =
    parsed.pathname === '/api/profiles/sessions' ? (archivedLoads?.begin(parsed.searchParams, scope) ?? null) : null

  return connectionId =>
    load
      ? (path, fetch) => load.read(`${connectionId}\0${bootstrapFor(connectionId).basePath}`, path, fetch)
      : undefined
}

interface MergedSessionsOptions {
  /** The bridge's Archived loads; without them every read is sent. */
  archivedLoads?: ArchivedLoads
  pinnedConnectionId?: null | string
}

export async function fetchMergedBrowserSessions<T>(
  request: HermesApiRequest,
  relays: BrowserSavedConnections,
  bootstrapFor: (connectionId: string) => BrowserBootstrap,
  options?: MergedSessionsOptions
): Promise<T> {
  const parsed = new URL(request.path, 'http://webapp.local')
  const timeoutMs = Math.min(request.timeoutMs ?? RELAYED_SESSION_LIST_TIMEOUT_MS, RELAYED_SESSION_LIST_TIMEOUT_MS)

  // A relayed secondary pop-out is pinned to one saved gateway (HADESK-151):
  // keep the single-gateway read and its legacy `/api/sessions` 404 fallback,
  // without fanning out to Hub or other saved gateways.
  if (options?.pinnedConnectionId) {
    return fetchPinnedGatewaySessions<T>(options.pinnedConnectionId, request, parsed, relays, bootstrapFor, timeoutMs)
  }

  const owner = request.connectionId || LOCAL_CONNECTION_ID
  // A pinned pop-out reads one gateway once per page, so only a merged read takes an Archived load.
  const readsOf = archivedGatewayReads(request, parsed, bootstrapFor, options)

  const startPrimary = (singleGateway = false) =>
    fetchGatewaySessions(bootstrapFor(owner), request, parsed.pathname, parsed.searchParams, {
      passive: false,
      read: readsOf(owner),
      singleGateway
    }).then(
      raw => ({ ok: true as const, response: tagRegistrySessionResponse(request.path, raw, owner) }),
      error => ({ error, ok: false as const, response: null })
    )

  const cachedGateways = relays.cachedGateways()?.filter(row => !isAgentToolsOnlyConnection(row)) ?? null

  // Warm single-gateway fast path: no merge needed, so forward the requested
  // offset directly without rereading preceding pages.
  if (cachedGateways !== null && cachedGateways.length === 0) {
    const primaryResult = await startPrimary(true)

    if (!primaryResult.ok) {
      throw primaryResult.error
    }

    return primaryResult.response as T
  }

  // On a cold local load, start the primary read immediately without waiting
  // on `/api/gateway-connections` so a stalled registry read never blocks a
  // healthy local sidebar. Remote owners need the registry entry to resolve
  // their relay bootstrap first, and warm loads kick off secondaries in the
  // same tick ahead of the primary so primary stays last in fetch order.
  const eagerLocalPrimary = owner === LOCAL_CONNECTION_ID && cachedGateways === null ? startPrimary(false) : null
  const savedRemotes = await resolveSavedGatewaysBounded(relays, timeoutMs)

  if (savedRemotes.length === 0) {
    const primaryResult = await (eagerLocalPrimary ?? startPrimary(true))

    if (!primaryResult.ok) {
      throw primaryResult.error
    }

    return (
      eagerLocalPrimary
        ? sliceSingleGatewayResponse(primaryResult.response, parsed.pathname, parsed.searchParams)
        : primaryResult.response
    ) as T
  }

  const secondaryIds = [
    ...(owner !== LOCAL_CONNECTION_ID ? [LOCAL_CONNECTION_ID] : []),
    ...savedRemotes.map(row => row.id).filter(id => id !== owner)
  ]

  const secondaryPromises = secondaryIds.map(async connectionId => {
    try {
      const raw = await fetchGatewaySessions(
        bootstrapFor(connectionId),
        { method: 'GET', path: request.path },
        parsed.pathname,
        parsed.searchParams,
        { passive: true, read: readsOf(connectionId), timeoutMs }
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

  const primaryPromise = eagerLocalPrimary ?? startPrimary()
  const [primaryResult, secondaryResults] = await Promise.all([primaryPromise, Promise.all(secondaryPromises)])
  const okSecondaries = secondaryResults.filter(
    (result): result is { connectionId: string; ok: true; response: unknown } => result.ok
  )

  if (!primaryResult.ok && okSecondaries.length === 0) {
    throw primaryResult.error
  }

  const primaryResponse = primaryResult.ok ? primaryResult.response : null
  const primaryUnavailable = !primaryResult.ok
  const expectedConnections = [owner, ...secondaryIds]

  if (parsed.pathname === '/api/profiles/sessions/sidebar') {
    return mergeSidebarGatewayResponses(
      owner,
      primaryResponse,
      primaryUnavailable,
      okSecondaries,
      expectedConnections,
      parsed.searchParams
    ) as T
  }

  return mergeFlatGatewayResponses(
    owner,
    primaryResponse,
    primaryUnavailable,
    okSecondaries,
    expectedConnections,
    parsed.searchParams
  ) as T
}
