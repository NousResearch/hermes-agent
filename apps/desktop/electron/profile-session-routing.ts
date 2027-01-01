import { mapWithConcurrency } from './map-with-concurrency'
import type { RegistrySessionTotals } from './registry-session-merge'
import { carryListSync, LIST_SYNC_PARAM, pagedByCursor } from './session-list-sync-mark'
import { deriveProfilesTruncated } from './session-slice-assembly'

export interface SessionListResponse {
  sessions: unknown[]
  total: number
  [key: string]: unknown
}

// How many per-profile reads may be in flight at once. Each is one request on
// the shared 50-socket JSON pool (api-transport.ts); a gateway stall on a
// multi-profile account used to take the whole pool in one fan-out.
const PROFILE_READ_CONCURRENCY = 4

/** HTTP status an error carries (the REST helpers stamp `err.statusCode`), NaN when none. */
function httpStatusOf(error: unknown): number {
  return Number(error && typeof error === 'object' ? (error as { statusCode?: unknown }).statusCode : NaN)
}

/** True when a remote rejected a profile-scoped read because it cannot serve
 * that scope: 400 (invalid profile param) or 404 (profile does not exist).
 * Auth (401/403), transport, and 5xx failures are real errors — retrying
 * those would just relabel the failure. */
export function isRemoteProfileScopeError(error: unknown): boolean {
  const status = httpStatusOf(error)

  return status === 400 || status === 404
}

export interface ProfileSessionsResponse extends SessionListResponse {
  profile_totals: Record<string, number>
}

type FetchJsonForProfile = (profile: string | null, path: string) => Promise<unknown>

const REMOTE_SESSION_PAGE_LIMIT = 100

// The backend's `/api/profiles/sessions` page cap (FastAPI `le=500`).
const PROFILE_SESSION_PAGE_CAP = 500

/** Whether a read asks for the cross-profile Sessions list used by grouping. */
export function isAllProfilesSessionListRequest(method: string | undefined, path: string | undefined): boolean {
  if ((method || 'GET').toUpperCase() !== 'GET' || !path) {
    return false
  }

  let url: URL

  try {
    url = new URL(path, 'http://desktop.local')
  } catch {
    return false
  }

  if (url.pathname === '/api/profiles/sessions') {
    return (url.searchParams.get('profile') || 'all').trim() === 'all'
  }

  return (
    url.pathname === '/api/profiles/sessions/sidebar' &&
    (url.searchParams.get('recents_profile') || 'all').trim() === 'all'
  )
}

/** Paths whose session data must follow the legacy remote owner route. The fenced
 *  edit reads `/mutation-snapshot` before its PATCH; both must reach the backend that
 *  owns the row, or the revision fence compares against the wrong store (#138905). */
export function isRemoteSessionRequestPath(pathname: string): boolean {
  return /^\/api\/sessions\/[^/]+(?:\/(?:library-items|messages|messages\/around|messages\/\d+|mutation-snapshot|timeline))?$/.test(
    pathname
  )
}

function rowsOf(data: unknown): unknown[] {
  if (!data || typeof data !== 'object' || !('sessions' in data)) {
    return []
  }

  return Array.isArray(data.sessions) ? data.sessions : []
}

function tagRowsWithConnection(rows: unknown[], connectionId: string): void {
  for (const row of rows) {
    if (row && typeof row === 'object') {
      const session = row as Record<string, unknown>
      session.connection_id = connectionId
    }
  }
}

/** Tag the primary aggregate's rows with the connection that actually served them.
 *
 * The primary backend's rows carry no `connection_id`, and the renderer stamps
 * every untagged row with the window's ACTIVE connection. That works while the
 * window is on the primary. A window pinned to another gateway (e.g. an SSH box)
 * still gets the primary's local rows merged into its all-profiles list. Left
 * untagged, a local-only profile like `laptop` is filed under the remote gateway,
 * and opening it dials a profile that does not exist there. A window pinned to
 * nothing reads a bare row as This device's, so a primary served by a saved
 * remote is named there too (#168080). Only fills in rows
 * that have no tag yet, and does nothing when the primary IS the pinned
 * connection (the renderer's stamp is already right). */
export function tagPrimarySessionRows(
  data: unknown,
  primaryConnectionId: null | string | undefined,
  pinnedConnectionId: null | string | undefined
): unknown {
  const pinned = String(pinnedConnectionId ?? '').trim()
  const owner = String(primaryConnectionId ?? '').trim() || 'local'

  if (pinned ? pinned === owner : owner === 'local') {
    return data
  }

  for (const row of rowsOf(data)) {
    if (row && typeof row === 'object') {
      const session = row as Record<string, unknown>

      if (typeof session.connection_id !== 'string' || !session.connection_id.trim()) {
        session.connection_id = owner
      }
    }
  }

  const rawErrors = data && typeof data === 'object' ? (data as { errors?: unknown }).errors : null

  if (Array.isArray(rawErrors)) {
    for (const entry of rawErrors) {
      if (entry && typeof entry === 'object') {
        const error = entry as Record<string, unknown>

        if (typeof error.connection_id !== 'string' || !error.connection_id.trim()) {
          error.connection_id = owner
        }
      }
    }
  }

  return data
}

/** Preserve the registry source that served a session REST response.
 *
 * A registry-pinned request is dispatched directly to that remote host, so its
 * own session rows naturally omit Desktop's synthetic `connection_id`. Without
 * restoring that provenance, a `profile: "default"` row later resumes through
 * the legacy local primary instead of the active registry gateway. */
export function tagRegistrySessionResponse(path: string, data: unknown, connectionId: string): unknown {
  if (!data || typeof data !== 'object') {
    return data
  }

  const pathname = path.split('?', 1)[0].replace(/\/+$/, '')

  if (pathname === '/api/sessions' || pathname === '/api/profiles/sessions') {
    tagRowsWithConnection(rowsOf(data), connectionId)

    return data
  }

  if (pathname === '/api/profiles/sessions/sidebar') {
    const response = data as Record<string, unknown>

    for (const key of ['recents', 'cron', 'messaging']) {
      tagRowsWithConnection(rowsOf(response[key]), connectionId)
    }

    return data
  }

  if (/^\/api\/sessions\/[^/]+$/.test(pathname)) {
    const session = data as Record<string, unknown>
    session.connection_id = connectionId
  }

  return data
}

function sessionId(row: unknown): string | null {
  if (!row || typeof row !== 'object' || !('id' in row)) {
    return null
  }

  return typeof row.id === 'string' ? row.id : null
}

function nonNegativeNumber(value: unknown): number | null {
  return typeof value === 'number' && Number.isInteger(value) && value >= 0 ? value : null
}

function isPinned(row: unknown): boolean {
  return Boolean(row && typeof row === 'object' && 'pinned' in row && row.pinned)
}

function isArchived(row: unknown): boolean {
  return Boolean(row && typeof row === 'object' && 'archived' in row && row.archived)
}

export function profileSessionId(row: unknown): string | null {
  const id = sessionId(row)

  if (!id) {
    return null
  }

  const profile =
    row && typeof row === 'object' && 'profile' in row && typeof row.profile === 'string' ? row.profile : ''

  return `${profile}\0${id}`
}

export function connectionIdOf(row: unknown): string {
  return row && typeof row === 'object' && 'connection_id' in row && typeof row.connection_id === 'string'
    ? row.connection_id.trim()
    : ''
}

function connectionProfileSessionId(row: unknown): string | null {
  const base = profileSessionId(row)

  if (!base) {
    return null
  }

  return `${connectionIdOf(row)}\0${base}`
}

export function mergeProfileSessionWindow(rows: unknown[], offset: number, limit: number): unknown[] {
  const window = rows.slice(offset, offset + limit)
  const seenRows = new Set(window)
  const seenIds = new Set(window.map(profileSessionId).filter((id): id is string => id !== null))

  for (const row of rows.slice(offset + limit)) {
    if (!isPinned(row)) {
      continue
    }

    const id = profileSessionId(row)

    if ((id && seenIds.has(id)) || (!id && seenRows.has(row))) {
      continue
    }

    if (id) {
      seenIds.add(id)
    } else {
      seenRows.add(row)
    }

    window.push(row)
  }

  return window
}

/** Keep up to `limit` recency rows per gateway connection (plus pinned backfill)
 *  so an active local gateway never evicts a secondary remote gateway's unpinned
 *  profiles out of the resting sidebar. Single-connection inputs match
 *  `mergeProfileSessionWindow(rows, 0, limit)` verbatim. */
export function mergePerConnectionSessionWindow(rows: unknown[], limit: number): unknown[] {
  const cap = Math.max(1, limit)
  const kept: unknown[] = []
  const pinnedBackfill: unknown[] = []
  const countByConn = new Map<string, number>()
  const seenIds = new Set<string>()
  const seenRows = new Set<unknown>()

  for (const row of rows) {
    const id = connectionProfileSessionId(row)

    if ((id && seenIds.has(id)) || (!id && seenRows.has(row))) {
      continue
    }

    if (id) {
      seenIds.add(id)
    } else {
      seenRows.add(row)
    }

    const conn = connectionIdOf(row)
    const used = countByConn.get(conn) ?? 0

    if (used < cap) {
      countByConn.set(conn, used + 1)
      kept.push(row)
    } else if (isPinned(row)) {
      pinnedBackfill.push(row)
    }
  }

  return [...kept, ...pinnedBackfill]
}

/** Set by the reads that fill the sidebar, which groups chats by machine: a chat two saved connections
 *  both reach is then a row of each when they are known to be one machine. Flat lists (palette,
 *  /resume, Library) leave it out and get every chat once. Only Electron's merge reads it. */
const ROWS_PER_CONNECTION_PARAM = 'per_connection'

export const wantsRowsPerConnection = (searchParams: URLSearchParams): boolean =>
  searchParams.get(ROWS_PER_CONNECTION_PARAM) === '1'

export interface SidebarSessionSliceParams {
  cron: URLSearchParams
  messaging: URLSearchParams
  recents: URLSearchParams
}

/** Build the three remote-profile sidebar reads from one workspace scope. */
export function buildSidebarSessionSliceParams(searchParams: URLSearchParams): SidebarSessionSliceParams {
  const profile = (searchParams.get('recents_profile') || 'all').trim() || 'all'

  const slice = (limitKey: string, defaultLimit: string, extra: Record<string, string>) =>
    carryListSync(searchParams, new URLSearchParams({
      limit: searchParams.get(limitKey) || defaultLimit,
      offset: '0',
      min_messages: '1',
      archived: 'exclude',
      order: 'recent',
      [ROWS_PER_CONNECTION_PARAM]: '1',
      ...extra
    }))

  const recents = slice('recents_limit', '20', { profile })
  const recentsExclude = searchParams.get('recents_exclude')

  if (recentsExclude) {
    recents.set('exclude_sources', recentsExclude)
  }

  const messaging = slice('messaging_limit', '100', { profile })
  const messagingExclude = searchParams.get('messaging_exclude')

  if (messagingExclude) {
    messaging.set('exclude_sources', messagingExclude)
  }

  const messagingSources = searchParams.get('messaging_sources')

  if (messagingSources) {
    messaging.set('sources', messagingSources)
  }

  return {
    cron: slice('cron_limit', '50', { profile, source: 'cron' }),
    messaging,
    recents
  }
}

export type ProfileSessionAggregateRoute = 'global-remote' | 'primary'

export interface ProfileSessionAggregateRouteOptions {
  globalRemote: boolean
  primaryProfileRemoteOverride: boolean
}

export interface ProfileSessionAggregateFetchOptions extends ProfileSessionAggregateRouteOptions {
  fetchJsonForGlobalRemote: FetchJsonForProfile
}

/** One read of the aggregate. `servedBy`: the backend that answered it, null when none did; it never dials. */
export interface OwnedAggregateFetchOptions extends ProfileSessionAggregateFetchOptions {
  servedBy: () => Promise<unknown>
}

// The primary backend normally owns aggregate profile reads. In mixed remote
// mode, however, the active profile's explicit override owns that backend while
// the app-global remote remains the authority for inherited/default profiles.
export function resolveProfileSessionAggregateRoute({
  globalRemote,
  primaryProfileRemoteOverride
}: ProfileSessionAggregateRouteOptions): ProfileSessionAggregateRoute {
  return globalRemote && primaryProfileRemoteOverride ? 'global-remote' : 'primary'
}

interface SessionScanError {
  profile: string
  error: string
}

function errorsOf(data: unknown): SessionScanError[] | undefined {
  const errors = data && typeof data === 'object' ? (data as { errors?: unknown }).errors : undefined

  return Array.isArray(errors) && errors.length ? (errors as SessionScanError[]) : undefined
}

/** Fetch the primary backend's profile-aware session slice. The unified merge
 *  needs the prefix through offset + limit because it sorts and windows again.
 *  A failed read is still an empty page with `errors` naming the scope, so the
 *  renderer keeps the rows it could not re-read instead of clearing them. */
export async function fetchPrimaryProfileSessions(
  searchParams: URLSearchParams,
  fetchJsonForProfile: FetchJsonForProfile,
  options: { prefixForMerge?: boolean; aggregate?: ProfileSessionAggregateFetchOptions } = {}
): Promise<ProfileSessionsResponse> {
  const aggregate = options.aggregate
  const fetchJson =
    aggregate && resolveProfileSessionAggregateRoute(aggregate) === 'global-remote'
      ? aggregate.fetchJsonForGlobalRemote
      : fetchJsonForProfile

  try {
    const limit = Math.max(1, Number(searchParams.get('limit')) || 20)
    const offset = Math.max(0, Number(searchParams.get('offset')) || 0)

    // FastAPI bounds `limit` to `le=500`, so a deep sidebar page was a 422 (HADESK-1174).
    // Read it in backend-sized chunks: the merge prefix starts at 0, a single page at its
    // own offset; a page within the cap still makes exactly one call.
    if (options.prefixForMerge || limit > PROFILE_SESSION_PAGE_CAP) {
      const url = new URL(`/api/profiles/sessions?${searchParams}`, 'http://desktop.local')
      const profile = (searchParams.get('profile') || 'all').trim() || 'all'
      const start = options.prefixForMerge ? 0 : offset
      const page = (await readProfileSessionRows(
        url,
        profile,
        options.prefixForMerge ? limit + offset : limit,
        (_profile, path) => fetchJson(null, path),
        start
      )) as ProfileSessionsResponse

      return { ...page, limit, offset }
    }

    return (await fetchJson(null, `/api/profiles/sessions?${searchParams}`)) as ProfileSessionsResponse
  } catch (error) {
    const profile = (searchParams.get('profile') || '').trim() || 'all'

    return {
      sessions: [],
      total: 0,
      profile_totals: {},
      errors: [{ profile, error: error instanceof Error ? error.message : String(error) }]
    }
  }
}

/** One CONNECTED (already-pooled) registry gateway whose sessions belong in the
 *  unified list. `backends` carries the resolved descriptors: one per pooled
 *  (connection, profile) pair for ssh-scoped sources, a single shared host for
 *  remote/cloud. The caller resolves descriptors — this module only fetches,
 *  tags, and dedupes, so it stays unit-testable. */
export interface RegistrySessionSource {
  connectionId: string
  /** 'ssh' and forced-local backends each run as one profile; anything else is
   *  a shared host serving every profile via ?profile=. */
  kind: string
  backends: Array<{ descriptor: unknown; profileLabel: null | string }>
  /** SSH: named profiles served through the connection's default backend
   *  (no pooled backend of their own), as last read from its roster. */
  sharedProfiles?: string[]
  /** The connection's gateway install_id, when known. Sources sharing one are the same backend
   *  and count their session totals once; a source without one is never summed with another. */
  backendId?: string
}

type PinnedRegistrySessionSource = Pick<RegistrySessionSource, 'connectionId'> &
  Partial<Pick<RegistrySessionSource, 'backends' | 'kind' | 'sharedProfiles'>>

/**
 * A pinned registry request may use the aggregate route only when that
 * gateway is part of the already-pooled sources. Otherwise the aggregate
 * would look healthy while silently omitting the gateway the renderer asked
 * for, so the caller must keep the normal direct route instead.
 *
 * The legacy local/primary route is represented by the base aggregate rather
 * than a registry source and is therefore handled by the caller separately.
 */
export function hasPinnedRegistrySessionSource(
  connectionId: string | null | undefined,
  profile: string | null | undefined,
  sources: readonly PinnedRegistrySessionSource[],
  baseCoversLocal = true
): boolean {
  const required = String(connectionId ?? '').trim()
  const selectedProfile = String(profile ?? '').trim()

  if (!required || (required === 'local' && baseCoversLocal)) {
    return true
  }

  const source = sources.find(candidate => candidate.connectionId === required)

  if (!source) {
    return false
  }

  // Shared remote and cloud hosts serve every profile from one backend. An
  // absent profile is also allowed because the route can still be an explicit
  // all-profiles request without an ambient renderer profile.
  if (!selectedProfile || selectedProfile === 'all' || !source.kind || !source.backends) {
    return true
  }

  if (source.kind !== 'ssh' && source.kind !== 'local') {
    return true
  }

  return (
    source.backends.some(({ profileLabel }) => (profileLabel || 'default') === selectedProfile) ||
    Boolean(source.sharedProfiles?.includes(selectedProfile))
  )
}

/**
 * Whether a pinned all-gateways read may take the aggregate route: the pinned
 * gateway is a pooled registry source (`hasPinnedRegistrySessionSource`), or it
 * is the gateway the primary aggregate itself reads (`resolveBaseOwner`, see
 * `primaryAggregateConnectionId`). A URL/cloud registry primary is served by the
 * primary backend (reuseMatchingPrimaryRemoteBackend), so it is never pooled;
 * without the second rung a window on that primary always fell back to the
 * primary's own route, which reads no other gateway, and This device's chats
 * dropped out of the sidebar whenever the window followed a chat on the primary.
 * The owner is resolved only when the pooled check fails.
 */
export async function canAggregatePinnedRegistryRead(
  connectionId: string | null | undefined,
  profile: string | null | undefined,
  sources: readonly PinnedRegistrySessionSource[],
  baseCoversLocal: boolean,
  resolveBaseOwner: () => Promise<null | string>
): Promise<boolean> {
  if (hasPinnedRegistrySessionSource(connectionId, profile, sources, baseCoversLocal)) {
    return true
  }

  const pinned = String(connectionId ?? '').trim()

  return Boolean(pinned) && pinned === (await resolveBaseOwner())
}

/** include the local registry source when the primary aggregate is remote */
export function shouldIncludeLocalRegistrySessionSource(
  connectionId: string | null | undefined,
  baseCoversLocal = true
): boolean {
  return Boolean(String(connectionId ?? '').trim()) || !baseCoversLocal
}

export type GetJsonForDescriptor = (descriptor: unknown, path: string) => Promise<unknown>

/** One registry source's rows plus its first page (which carries the totals), or null
 *  when any page failed: a partial read must not contribute rows or a stale total. */
interface PagedSessionRows {
  rows: unknown[]
  first: unknown
  /** The agents the backend says it could not read. */
  failed: string[]
}

const failedAgentsOf = (page: unknown): string[] => {
  const errors = page && typeof page === 'object' ? (page as { errors?: unknown }).errors : null

  return Array.isArray(errors) ? errors.map(error => String(error?.profile ?? '').trim()).filter(Boolean) : []
}

/** The one place that says which agents an answer asked for and did not read, by machine. `missed` is what each gateway's
 *  own read missed; an agent the primary's read of the same machine (`owner`) covered was read. A machine read in full
 *  has no entry, and neither has one that did not answer: `uncovered_connections` names that one. */
export function unreadAgents(
  missed: ReadonlyMap<string, string[]>,
  answered: ReadonlySet<string>,
  owner: null | string,
  primary: unknown
): { unread_agents?: Record<string, string[]> } {
  const failed = failedAgentsOf(primary)

  const unread = [...missed].flatMap(([machine, agents]) => {
    const left = machine === owner && !failed.includes('all') ? agents.filter(name => failed.includes(name)) : agents

    return answered.has(machine) && left.length ? [[machine, left] as const] : []
  })

  return unread.length ? { unread_agents: Object.fromEntries(unread) } : {}
}

/** Read one registry source without sending a page larger than the backend cap. */
async function fetchSessionRowsInPages(
  basePath: string,
  searchParams: URLSearchParams,
  getPage: (path: string) => Promise<unknown>
): Promise<PagedSessionRows | null> {
  const requestedLimit = Number(searchParams.get('limit'))
  const requestedOffset = Number(searchParams.get('offset') || '0')

  const needsPaging =
    Number.isInteger(requestedLimit) &&
    requestedLimit > REMOTE_SESSION_PAGE_LIMIT &&
    Number.isInteger(requestedOffset) &&
    requestedOffset >= 0

  try {
    if (!needsPaging) {
      const page = await getPage(`${basePath}?${searchParams}`)

      return { rows: rowsOf(page), first: page, failed: failedAgentsOf(page) }
    }

    const sessions: unknown[] = []
    const backfilled: unknown[] = []
    const seenIds = new Set<string>()
    const backfilledIds = new Set<string>()
    const failed = new Set<string>()
    let first: unknown
    let pageOffset = requestedOffset
    let targetOffset = requestedOffset + requestedLimit

    while (pageOffset < targetOffset) {
      const pageParams = new URLSearchParams(searchParams)
      const pageLimit = Math.min(REMOTE_SESSION_PAGE_LIMIT, targetOffset - pageOffset)
      pageParams.set('limit', String(pageLimit))
      pageParams.set('offset', String(pageOffset))

      const page = await getPage(`${basePath}?${pageParams}`)
      first ??= page
      failedAgentsOf(page).forEach(name => failed.add(name))
      const pageRows = rowsOf(page)

      const total = nonNegativeNumber(page && typeof page === 'object' ? (page as { total?: unknown }).total : null)

      const windowedCount =
        total !== null ? Math.min(pageLimit, Math.max(0, total - pageOffset)) : Math.min(pageLimit, pageRows.length)

      for (const row of pageRows.slice(0, windowedCount)) {
        const id = profileSessionId(row)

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
        const id = profileSessionId(row)

        if ((id && seenIds.has(id)) || (id && backfilledIds.has(id))) {
          continue
        }

        if (id) {
          backfilledIds.add(id)
        }

        backfilled.push(row)
      }

      if (total !== null) {
        targetOffset = Math.min(targetOffset, total)
      }

      pageOffset += pageLimit
    }

    for (const row of backfilled) {
      const id = profileSessionId(row)

      if (id && seenIds.has(id)) {
        continue
      }

      if (id) {
        seenIds.add(id)
      }

      sessions.push(row)
    }

    return { rows: sessions, first, failed: [...failed] }
  } catch {
    return null
  }
}

/**
 * Every connected registry gateway's session rows for the unified Sessions
 * list (#88880), tagged with the owning `connection_id` + remote `profile` so
 * the renderer can route an open through the connection-scoped gateway.
 *
 * Hidden rows stay hidden: these reads NEVER pass `include_hidden`, so the
 * backend's default `hidden = 0` filter applies — Bot Mode canonical chats
 * (persisted hidden) are excluded from the global list exactly as local ones
 * are. Do not add include_hidden here; the Bots view has its own scoped
 * browser for those.
 *
 * A dead or erroring gateway contributes nothing rather than breaking the
 * sidebar. `missed` receives the agents a gateway was asked for and did not read.
 */
export async function fetchRegistrySessionRows(
  sources: RegistrySessionSource[],
  searchParams: URLSearchParams,
  getJson: GetJsonForDescriptor,
  reportedTotals?: Map<string, number>,
  answered?: Set<string>,
  missed?: Map<string, string[]>
): Promise<unknown[]> {
  const rows: unknown[] = []

  const recordTotals = (page: unknown, connectionId: string, profileLabel: null | string) => {
    if (!reportedTotals || !page || typeof page !== 'object') {
      return
    }

    const data = page as { total?: unknown; profile_totals?: unknown }
    const totals = data.profile_totals

    if (profileLabel === null) {
      // An older aggregate without profile_totals keeps its existing row-count fallback;
      // assigning its grand total to "default" would double-count named profile rows.
      if (totals && typeof totals === 'object' && !Array.isArray(totals)) {
        for (const [profile, value] of Object.entries(totals)) {
          const count = nonNegativeNumber(value)

          if (count !== null) {
            reportedTotals.set(`${connectionId}\0${profile}`, count)
          }
        }
      }

      return
    }

    const count = nonNegativeNumber(data.total)

    if (count !== null) {
      reportedTotals.set(`${connectionId}\0${profileLabel || 'default'}`, count)
    }
  }

  const tag = (sourceRows: unknown[], connectionId: string, profileLabel: null | string) => {
    for (const row of sourceRows) {
      if (!row || typeof row !== 'object') {
        continue
      }

      const session = row as Record<string, unknown>

      if (profileLabel !== null) {
        session.profile = profileLabel
      } else if (typeof session.profile !== 'string' || !session.profile) {
        session.profile = 'default'
      }

      session.is_default_profile = false
      session.connection_id = connectionId
      rows.push(session)
    }

    answered?.add(connectionId)
  }

  // Each backend's own list, labelled with the profile it runs as. Returns the ones that did not answer.
  const readEachBackend = async (source: RegistrySessionSource): Promise<string[]> => {
    const silent = await Promise.all(
      source.backends.map(async ({ descriptor, profileLabel }) => {
        const params = new URLSearchParams(searchParams)
        params.delete('profile')
        const read = await fetchSessionRowsInPages('/api/sessions', params, path => getJson(descriptor, path))

        if (read) {
          recordTotals(read.first, source.connectionId, profileLabel || 'default')
          tag(read.rows, source.connectionId, profileLabel || 'default')
        }

        return read ? [] : [profileLabel || 'default']
      })
    )

    return silent.flat()
  }

  await Promise.all(
    sources.map(async source => {
      if (source.kind === 'local') {
        // Forced-local backends each own a separate state.db, so read every
        // profile backend independently.
        await readEachBackend(source)

        return
      }

      // SSH, remote, and cloud hosts share one HERMES_HOME across their
      // profile descriptors. Read the aggregate once through the first
      // connected backend and preserve the profile labels returned by it.
      const shared = source.backends[0]

      if (!shared) {
        return
      }

      const params = new URLSearchParams(searchParams)
      params.set('profile', 'all')
      const getShared = (path: string) => getJson(shared.descriptor, path)
      const aggregate = await fetchSessionRowsInPages('/api/profiles/sessions', params, getShared)

      if (aggregate) {
        recordTotals(aggregate.first, source.connectionId, null)
        tag(aggregate.rows, source.connectionId, null)
        missed?.set(source.connectionId, aggregate.failed)

        return
      }

      // Older SSH runtime without the aggregator: its named profiles run as
      // their own pooled backends, so each one reads its own list.
      if (source.kind === 'ssh') {
        const silent = await readEachBackend(source)
        missed?.set(source.connectionId, silent)

        return
      }

      // Older remote without the aggregator: its own default-profile list.
      const flat = new URLSearchParams(searchParams)
      flat.delete('profile')
      const read = await fetchSessionRowsInPages('/api/sessions', flat, getShared)

      if (read) {
        recordTotals(read.first, source.connectionId, 'default')
        tag(read.rows, source.connectionId, null)
      }
    })
  )

  return rows
}

/**
 * The saved gateways a unified session answer holds no rows from: every saved connection that did
 * not answer, because it is not connected (a sidebar refresh never dials) or its read failed. The
 * renderer keeps those gateways' rows until an answer covers them. A gateway that answered with no
 * rows is covered; a removed one is not saved, so its rows go.
 *
 * This machine counts as covered when the answer's own base read it (`localCovered`): a local
 * primary's aggregate, or a window pinned to This device. With a remote primary the base is that
 * remote, so This device is covered only once its own registry source answered; otherwise an answer
 * that never read it would tell the renderer to drop This device's chats.
 */
export function uncoveredRegistryConnections(
  saved: readonly { id: string; kind?: string }[] | undefined,
  answered: ReadonlySet<string>,
  localCovered = true
): string[] {
  return (saved ?? [])
    .filter(({ id, kind }) => !answered.has(id) && !(localCovered && (kind === 'local' || id === 'local')))
    .map(({ id }) => id)
}

/** An all-profiles session answer that read no saved gateway itself (the local fast path, a pinned
 *  gateway's own route) names the saved gateways it did not read, besides the pinned one; an answer
 *  that already names them, any other request, and a machine with none saved are left untouched.
 *  A pinned gateway's own route reads that gateway alone, so This device counts as read only when it
 *  is the pin, or, unpinned, when the primary is local (`baseCoversLocal`). */
export function withUncoveredConnections(
  request: { method?: string; path?: string } | undefined,
  response: unknown,
  saved: readonly { id: string; kind?: string }[] | undefined,
  pinned: null | string | undefined,
  baseCoversLocal = true
): unknown {
  const pin = String(pinned ?? '').trim()
  const others = uncoveredRegistryConnections(saved, new Set(), pin ? pin === 'local' : baseCoversLocal)

  if (!others.length || !isAllProfilesSessionListRequest(request?.method, request?.path) || !response || typeof response !== 'object') {
    return response
  }

  // A pinned gateway that is the only one saved still names its coverage (an empty list), so the
  // renderer records the rows it just answered with.
  const uncovered = others.filter(id => id !== pin)

  const answer = response as Record<string, { uncovered_connections?: string[] } | undefined>
  const slices = 'recents' in answer ? [answer.recents, answer.cron, answer.messaging] : [answer]

  for (const slice of slices) {
    if (slice && typeof slice === 'object' && slice.uncovered_connections === undefined) {
      slice.uncovered_connections = uncovered
    }
  }

  return response
}

/**
 * The remote-profile query scope for a per-profile override read: the remote
 * alias when the override is a managed SSH connection with a configured
 * `remoteProfile` (the remote knows THAT name, not the Desktop label), else
 * the Desktop profile name itself. Empty only for an empty profile — every
 * concrete scope, `default` included, is named on the wire so a multi-profile
 * backend opens that profile's state.db instead of its launch profile's.
 */
export function remoteProfileQueryScope(profile: string, remoteProfileAlias?: null | string): string {
  const configured = String(remoteProfileAlias || '').trim()

  if (configured && configured !== 'default') {
    return configured
  }

  return String(profile || '').trim()
}

/** Options for {@link fetchRemoteProfileSessions}. */
export interface RemoteProfileSessionsOptions {
  /** Managed-SSH `remoteProfile` mapping, when the remote knows the profile
   * under a different name than the Desktop label. */
  remoteProfileAlias?: null | string
}

/**
 * #64999: stamp a remote session list's rows WITHOUT manufacturing labels.
 * The remote's own `profile` stamp is authoritative — overwriting it with the
 * Desktop connection-scope name relabeled rows from the backend's other
 * profiles (one remote URL shared by `wife` and `dad` scopes showed the launch
 * profile's sessions under both). The legacy label only backfills rows an
 * older remote returned unowned.
 *
 * Mutates and returns `rows` in place, mirroring the old splice behavior.
 */
export function tagRemoteSessionRows(rows: unknown[], scope: string): unknown[] {
  for (const row of rows) {
    if (!row || typeof row !== 'object') {
      continue
    }

    const session = row as Record<string, unknown>
    const owned = typeof session.profile === 'string' && session.profile.trim() !== ''

    if (!owned) {
      session.profile = scope
    }

    if (session.profile === scope) {
      session.is_default_profile = false
    }
  }

  return rows
}

/**
 * #64999: a per-session read/mutation against a per-profile override must be
 * scoped for a multi-profile remote (an unscoped /api/sessions/{id} opens the
 * backend's launch-profile state.db, so a resume 4007s even though the row
 * exists — under its real owner). Returns the path with the owner scope
 * applied; a legacy single-profile scope (`''`) keeps the path bare.
 */
export function pathWithRemoteOwnerScope(path: string, scope: string): string {
  const scoped = String(scope || '').trim()

  if (!scoped) {
    return path
  }

  const url = new URL(path, 'http://hermes.local')
  url.searchParams.set('profile', scoped)

  return `${url.pathname}${url.search}${url.hash}`
}

/** The legacy per-profile remote route for one session request: every non-profile query
 *  param survives (pagination on reads; a DELETE's request_id/expected_revision/
 *  expected_generation live only in the query) and the owner scope replaces ?profile=. */
export function remoteOwnerRoutePath(pathname: string, searchParams: URLSearchParams, ownerScope: string): string {
  const params = new URLSearchParams(searchParams)
  params.delete('profile')
  const query = params.toString()

  return pathWithRemoteOwnerScope(query ? `${pathname}?${query}` : pathname, ownerScope)
}

export async function fetchRemoteProfileSessions(
  profile: string,
  searchParams: URLSearchParams,
  fetchJsonForProfile: FetchJsonForProfile,
  options: RemoteProfileSessionsOptions = {}
): Promise<SessionListResponse> {
  const params = new URLSearchParams(searchParams)
  // #64999: a per-profile override can point at a MULTI-profile backend — one
  // `hermes serve` hosting several profiles — and an unscoped /api/sessions
  // reads whichever profile the backend process was launched under. Name the
  // scope so the rows provably belong to it; the remote's own stamps then
  // carry the authoritative identity (main.ts no longer relabels).
  const scope = remoteProfileQueryScope(profile, options.remoteProfileAlias)

  const fetchPage = async (pageParams: URLSearchParams): Promise<SessionListResponse> => {
    pageParams.delete('profile')

    if (scope) {
      pageParams.set('profile', scope)

      try {
        return (await fetchJsonForProfile(profile, `/api/sessions?${pageParams}`)) as SessionListResponse
      } catch (error) {
        // A remote that rejects the scope (400 unknown profile / 404 profile
        // does not exist) proves it serves a single launch profile natively —
        // the legacy shape this code was written for. Fall back to the
        // remote's own database exactly as before; auth/transport/5xx errors
        // are real failures and propagate.
        if (!isRemoteProfileScopeError(error)) {
          throw error
        }

        pageParams.delete('profile')
      }
    }

    return (await fetchJsonForProfile(profile, `/api/sessions?${pageParams}`)) as SessionListResponse
  }

  const requestedLimit = Number(params.get('limit'))
  const requestedOffset = Number(params.get('offset') || '0')

  const needsPaging =
    Number.isInteger(requestedLimit) &&
    requestedLimit > REMOTE_SESSION_PAGE_LIMIT &&
    Number.isInteger(requestedOffset) &&
    requestedOffset >= 0

  if (!needsPaging) {
    return fetchPage(params)
  }

  const sessions: unknown[] = []
  const backfilled: unknown[] = []
  const seenIds = new Set<string>()
  const backfilledIds = new Set<string>()
  let firstPage: SessionListResponse | null = null
  let pageOffset = requestedOffset
  let targetOffset = requestedOffset + requestedLimit

  while (pageOffset < targetOffset) {
    const pageParams = new URLSearchParams(params)
    const pageLimit = Math.min(REMOTE_SESSION_PAGE_LIMIT, targetOffset - pageOffset)
    pageParams.set('limit', String(pageLimit))
    pageParams.set('offset', String(pageOffset))

    const page = await fetchPage(pageParams)
    firstPage ??= page

    const total = nonNegativeNumber(page.total)
    const pageRows = rowsOf(page)

    const windowedCount =
      total !== null ? Math.min(pageLimit, Math.max(0, total - pageOffset)) : Math.min(pageLimit, pageRows.length)

    // /api/sessions appends pinned rows that fall outside the requested
    // window. Keep those aside until all ordinary pages have been joined so
    // pagination preserves the same order as one larger request.
    for (const row of pageRows.slice(0, windowedCount)) {
      const id = sessionId(row)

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
      const id = sessionId(row)

      if ((id && seenIds.has(id)) || (id && backfilledIds.has(id))) {
        continue
      }

      if (id) {
        backfilledIds.add(id)
      }

      backfilled.push(row)
    }

    if (total !== null) {
      targetOffset = Math.min(targetOffset, total)
    }

    pageOffset += pageLimit
  }

  for (const row of backfilled) {
    const id = sessionId(row)

    if (!id || backfilledIds.has(id)) {
      sessions.push(row)
    }
  }

  const total = nonNegativeNumber(firstPage?.total)

  return {
    ...(firstPage || {}),
    sessions,
    total: total ?? sessions.length,
    limit: requestedLimit,
    offset: requestedOffset
  }
}

/** A remote profile's session list for the unified sidebar. The fetch itself is
 *  profile-scoped (#64999); the remote's own stamps carry the authoritative identity — never
 *  relabel rows with the Desktop scope name. */
export async function fetchProfileRemoteSessionList(
  profile: string,
  searchParams: URLSearchParams,
  fetchJsonForProfile: FetchJsonForProfile,
  remoteProfileAlias?: null | string
): Promise<SessionListResponse> {
  const data = await fetchRemoteProfileSessions(profile, searchParams, fetchJsonForProfile, { remoteProfileAlias })
  const rows = tagRemoteSessionRows(data.sessions, remoteProfileQueryScope(profile, remoteProfileAlias) || profile)

  return { ...data, sessions: rows }
}

/** Per-profile budget for one remote's session read inside a sidebar aggregate.
 * A healthy remote answers in well under a second; a dead URL hangs until the
 * 180s backend readiness deadline. The aggregate must not inherit that deadline
 * (#75712) — each remote gets this budget, then contributes an error entry
 * instead of rows. */
export const REMOTE_PROFILE_SESSION_BUDGET_MS = 10_000

/** One remote profile's settled contribution to a sidebar aggregate: rows when
 *  it answered inside its budget, otherwise a named error. Never a rejection —
 *  one dead remote must not take the other profiles' rows down with it. */
export interface RemoteProfileSessionsOutcome {
  profile: string
  list: SessionListResponse | null
  error: string | null
}

/**
 * #75712: fetch every remote profile's session list, each under its own
 * bounded budget, and settle each outcome instead of letting one unavailable
 * remote block (or silently vanish from) the whole sidebar aggregate. The
 * underlying fetch keeps running past its budget — a remote that is merely
 * still booting can answer on a later refresh.
 */
export async function settleRemoteProfileSessions(
  remoteProfiles: readonly string[],
  fetchRemote: (profile: string) => Promise<unknown>,
  options: { budgetMs?: number } = {}
): Promise<RemoteProfileSessionsOutcome[]> {
  const budgetMs = options.budgetMs ?? REMOTE_PROFILE_SESSION_BUDGET_MS

  return Promise.all(
    remoteProfiles.map(async profile => {
      let timer: ReturnType<typeof setTimeout> | undefined

      try {
        const list = (await Promise.race([
          fetchRemote(profile),
          new Promise<never>((_, reject) => {
            timer = setTimeout(
              () => reject(new Error(`remote profile "${profile}" did not respond within ${budgetMs}ms`)),
              budgetMs
            )
          })
        ])) as SessionListResponse

        return { profile, list, error: null }
      } catch (error) {
        return {
          profile,
          list: null,
          error: error instanceof Error ? error.message : String(error)
        }
      } finally {
        if (timer) {
          clearTimeout(timer)
        }
      }
    })
  )
}

/** Fold each settled remote outcome (#75712) into the unified aggregate:
 *  answering remotes contribute rows and their real per-profile total; a
 *  dead or still-pending remote drops its stale local total and is NAMED in
 *  the returned error entries instead of silently vanishing. Returns the
 *  updated grand total plus the collected errors so they can ride the
 *  response payload. */
export function applyRemoteProfileSessionOutcomes(
  outcomes: readonly RemoteProfileSessionsOutcome[],
  merged: unknown[],
  profileTotals: Record<string, number>,
  total: number
): { total: number; errors: Array<{ profile: string; error: string }> } {
  const errors: Array<{ profile: string; error: string }> = []

  for (const { profile, list, error } of outcomes) {
    if (!list) {
      delete profileTotals[profile] // dead remote → drop its stale local total too
      errors.push({ profile, error: error || 'unavailable' })

      continue
    }

    const rows = rowsOf(list)
    merged.push(...rows)
    profileTotals[profile] = Number(list.total) || rows.length
    total += profileTotals[profile]
  }

  return { total, errors }
}

function archivedOnlyWindow(merged: unknown[], offset: number, limit: number): unknown[] {
  const window = mergeProfileSessionWindow(merged.filter(isArchived), offset, limit)
  const ids = new Set(window.map(profileSessionId).filter((id): id is string => id !== null))

  for (const row of merged) {
    const id = profileSessionId(row)

    if (!isArchived(row) && isPinned(row) && !(id && ids.has(id))) {
      if (id) {
        ids.add(id)
      }

      window.push(row)
    }
  }

  return window
}

/** The profile a remote override's rows are stamped with: an SSH override may serve its
 *  Desktop profile under another name (`remoteProfile: 'prod'`), and the remote's own stamp is
 *  authoritative. A list without one consistent profile keeps the requested key. */
function remoteOwnerProfileKey(profile: string, rows: unknown[]): string {
  const keys = new Set(
    rows.map(row =>
      row && typeof row === 'object' && 'profile' in row && typeof row.profile === 'string' ? row.profile.trim() : ''
    )
  )
  const [only] = [...keys]

  return keys.size === 1 && only ? only : profile
}

/** The owner scope the sidebar's Load more flags describe, with its per-profile totals
 *  (HADESK-1174): the primary/override snapshot taken before registry rows extend it and
 *  re-keyed to each remote override's row profile, or a pinned gateway's own totals. */
export function ownerSessionScope(
  primaryProfileTotals: Record<string, number>,
  outcomes: readonly RemoteProfileSessionsOutcome[],
  pinnedConnectionId: null | string | undefined,
  primaryConnectionId: null | string | undefined,
  registryTotals?: RegistrySessionTotals
): { agentTotals: AgentTotals; ownerConnectionId: null | string; profileTotals: Record<string, number> } {
  const pinned = String(pinnedConnectionId ?? '').trim()
  const primary = String(primaryConnectionId ?? '').trim() || null

  const aliases = new Map(outcomes.flatMap(({ profile, list }) => (list ? [[profile, remoteOwnerProfileKey(profile, rowsOf(list))]] : [])))
  // Accumulate totals by final row profile key so an SSH alias sharing a local profile name never overwrites it.
  const counts = new Map<string, number>()
  for (const [profile, total] of Object.entries(primaryProfileTotals)) {
    const key = aliases.get(profile) ?? profile
    counts.set(key, (counts.get(key) ?? 0) + total)
  }
  const own = Object.fromEntries(counts)
  // The primary's rows go under `''` when no saved connection names it.
  const agentTotals = { ...Object.fromEntries(registryTotals ?? []), [primary ?? '']: own }

  return pinned && pinned !== primary
    ? { agentTotals, ownerConnectionId: pinned, profileTotals: { ...(registryTotals?.get(pinned) ?? {}) } }
    : { agentTotals, ownerConnectionId: primary, profileTotals: own }
}

/** How many chats each connection holds per profile. `profile_totals` counts a name two machines share
 *  as one agent, so it cannot say whether either agent's list is complete. */
export type AgentTotals = Record<string, Record<string, number>>

/** Compose the unified aggregate's response (#75712): failures ride the
 *  payload, not the void — base scan errors and each dead remote's named
 *  error entry are merged into `errors` so a failed remote profile is
 *  identifiable. On an archived-only page the cursor counts archived rows
 *  only, as `total` does, and live pins ride after the window: a window over
 *  every merged row lets a page of newer pins stop the Archived loader before
 *  an older archived row. The primary prefix reads enough archived rows for
 *  that even from an older backend whose pins took cursor positions. */
export function composeUnifiedSessionResponse(
  base: unknown,
  merged: unknown[],
  offset: number,
  limit: number,
  total: number,
  profileTotals: Record<string, number>,
  extraErrors: Array<{ profile: string; error: string }>,
  options: {
    archivedOnly?: boolean
    perConnectionWindow?: boolean
    /** The owner scope's per-profile totals; when given, the answer carries the
     *  `profiles_truncated` flags for the window it returns (HADESK-1174). */
    ownerProfileTotals?: Record<string, number>
    ownerConnectionId?: null | string
    requireOwnerTag?: boolean
    /** Every connection's own per-profile totals, by the id its rows are tagged with. */
    agentTotals?: AgentTotals
  } = {}
) {
  const baseErrors = Array.isArray((base as { errors?: unknown })?.errors)
    ? (base as { errors: Array<{ profile: string; error: string }> }).errors
    : []

  const scanErrors = [...baseErrors, ...extraErrors]
  const sessions = options.archivedOnly
    ? archivedOnlyWindow(merged, offset, limit)
    : options.perConnectionWindow && offset === 0
      ? mergePerConnectionSessionWindow(merged, limit)
      : mergeProfileSessionWindow(merged, offset, limit)
  const truncated = options.archivedOnly
    ? {}
    : deriveProfilesTruncated(sessions, options.ownerProfileTotals, { ownerConnectionId: options.ownerConnectionId, requireOwnerTag: options.requireOwnerTag })

  return {
    ...(base as Record<string, unknown>),
    sessions,
    total,
    profile_totals: profileTotals,
    limit,
    offset,
    ...(options.ownerProfileTotals === undefined ? {} : { profiles_truncated: truncated }),
    ...(options.agentTotals ? { agent_totals: options.agentTotals } : {}),
    ...(scanErrors.length ? { errors: scanErrors } : {})
  }
}

/**
 * #85834: which remote profile owns `sessionId`, when a /api/sessions/{id}
 * caller supplied no profile hint. Reads the same per-remote lists the list
 * endpoints splice into the sidebar (each fetch is per-profile, so a hit IS
 * the owner). Dead remotes contribute nothing; returns null when no remote
 * lists the id — the intercept then falls through to the local backend
 * exactly as before.
 */
export async function findRemoteOwnerProfileForSession(
  sessionId: string,
  remoteProfiles: readonly string[],
  listForProfile: (profile: string, searchParams: URLSearchParams) => Promise<SessionListResponse | null>
): Promise<null | string> {
  if (!sessionId || remoteProfiles.length === 0) {
    return null
  }

  const params = new URLSearchParams()
  params.set('limit', '200')
  params.set('offset', '0')
  // An ownership lookup, not a chat list: one-shot, kanban and tool runs count. Older gateways ignore it.
  params.set('include_internal', '1')

  // Bounded: each lookup is one socket from the shared 50-slot JSON pool, so a
  // stalled multi-profile gateway must not consume the whole pool in one scan.
  const matches = await mapWithConcurrency(remoteProfiles, PROFILE_READ_CONCURRENCY, async profile => {
    const list = await listForProfile(profile, params).catch(() => null)
    const rows = Array.isArray(list?.sessions) ? (list.sessions as Array<Record<string, unknown>>) : []

    return rows.some(row => row?.id === sessionId || row?._lineage_root_id === sessionId) ? profile : null
  })

  return matches.find(profile => profile !== null) ?? null
}

const SIDEBAR_SLICES = ['recents', 'cron', 'messaging'] as const

type FetchProfilePage = (profile: string, path: string) => Promise<unknown>

type ProfileRead = { profile: string; data: any } | { profile: string; error: string }

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error)
}

function recencyOf(row: any): number {
  return Number(row?.last_active || row?.started_at || 0)
}

function sortedWindow(rows: unknown[], key: (row: any) => number, offset: number, limit: number): unknown[] {
  return mergeProfileSessionWindow([...rows].sort((a, b) => key(b) - key(a)), offset, limit)
}

function failedProfiles(errors: SessionScanError[]): Record<string, { failed: true; retry: true; error: string }> {
  return Object.fromEntries(
    errors.filter(err => err.profile).map(err => [err.profile, { failed: true, retry: true, error: err.error || '' }])
  )
}

async function readEachProfile(
  profiles: readonly string[],
  read: (profile: string) => Promise<unknown>
): Promise<ProfileRead[]> {
  // Bounded: a sidebar refresh fans out over every remote profile, and each
  // read holds one of the shared JSON pool's 50 sockets; unbounded, one stalled
  // gateway burst starved every interactive call (#HADESK-916). Order is the
  // profiles order, as `Promise.all` gave.
  return mapWithConcurrency(profiles, PROFILE_READ_CONCURRENCY, async profile => {
    try {
      return { profile, data: (await read(profile)) as any }
    } catch (error) {
      return { profile, error: errorMessage(error) }
    }
  })
}

/** One scope's rows from `start` through `start + want`, in backend-sized pages. Pinned
 *  backfill repeats across pages; keep one row per profile/session before the merged list
 *  is sorted and windowed. The first page carries totals; errors and storage accumulate
 *  across pages, so a later failed page is not reported as a complete read. */
async function readProfileSessionRows(
  url: URL,
  profile: string,
  want: number,
  fetchPage: FetchProfilePage,
  start = 0
) {
  const end = start + want
  let first: any
  const rows: unknown[] = []
  const seen = new Set<string>()
  const errors: SessionScanError[] = []
  const storage: Record<string, unknown> = {}
  // An archived-only prefix needs `want` ARCHIVED rows. An older backend lets
  // live pins take cursor positions, so read on until enough archived rows
  // arrived, the backend runs out, or a page brings no new row.
  const archivedOnly = url.searchParams.get('archived') === 'only'
  let archivedRows = 0

  for (let offset = start; ; ) {
    const params = new URLSearchParams(url.searchParams)
    const remaining = archivedOnly ? want - archivedRows : end - offset
    const limit = Math.min(PROFILE_SESSION_PAGE_CAP, Math.max(0, remaining))
    params.set('limit', String(limit))
    params.set('offset', String(offset))
    params.set('profile', profile)

    const page = (await fetchPage(profile, `${url.pathname}?${params}`)) as any
    const pageRows = rowsOf(page)
    first ??= page

    for (const error of errorsOf(page) ?? []) {
      if (!errors.some(seenError => seenError.profile === error.profile && seenError.error === error.error)) {
        errors.push(error)
      }
    }

    if (page?.storage && typeof page.storage === 'object') {
      Object.assign(storage, page.storage)
    }

    let newRows = 0

    for (const row of pageRows) {
      const id = profileSessionId(row)

      if (id && seen.has(id)) {
        continue
      }

      rows.push(row)
      newRows += 1
      archivedRows += isArchived(row) ? 1 : 0

      if (id) {
        seen.add(id)
      }
    }

    offset += limit

    const total = nonNegativeNumber(page?.total)

    const done = archivedOnly
      ? newRows === 0 || archivedRows >= Math.min(want, total ?? want)
      : offset >= end || pageRows.length < limit

    if (done) {
      return { ...first, sessions: rows, errors, ...(first?.storage || Object.keys(storage).length ? { storage } : {}) }
    }
  }
}

async function allProfilesSessionList(url: URL, profiles: readonly string[], fetchPage: FetchProfilePage) {
  const limit = Math.max(0, Number(url.searchParams.get('limit') ?? 20) || 0)
  const offset = Math.max(0, Number(url.searchParams.get('offset')) || 0)
  const created = url.searchParams.get('order') === 'created'
  const reads = await readEachProfile(profiles, profile => readProfileSessionRows(url, profile, limit + offset, fetchPage))

  const rows: unknown[] = []
  const totals: Record<string, number> = {}
  const errors: SessionScanError[] = []
  const storage: Record<string, unknown> = {}

  for (const read of reads) {
    if ('error' in read) {
      errors.push({ profile: read.profile, error: read.error })

      continue
    }

    rows.push(...rowsOf(read.data))
    Object.assign(totals, read.data?.profile_totals)
    Object.assign(storage, read.data?.storage)
    errors.push(...(errorsOf(read.data) ?? []))
  }

  const key = created ? (row: any) => Number(row?.started_at || 0) : recencyOf

  return {
    sessions: sortedWindow(rows, key, offset, limit),
    total: Object.values(totals).reduce((sum, n) => sum + (Number(n) || 0), 0),
    profile_totals: totals,
    limit,
    offset,
    errors,
    storage
  }
}

async function allProfilesSidebar(url: URL, profiles: readonly string[], fetchPage: FetchProfilePage) {
  const cap = (key: string, fallback: number) =>
    Math.min(Math.max(Number(url.searchParams.get(key)) || fallback, 1), PROFILE_SESSION_PAGE_CAP)

  const caps = { recents: cap('recents_limit', 20), cron: cap('cron_limit', 50), messaging: cap('messaging_limit', 100) }

  // A marked read goes past one page: by cursor, or by offset where the gateway has none.
  if (url.searchParams.has(LIST_SYNC_PARAM)) {
    caps.recents = Math.max(Math.floor(Number(url.searchParams.get('recents_limit'))) || 20, 1)
  }

  const reads = await readEachProfile(profiles, async profile => {
    const params = new URLSearchParams(url.searchParams)
    params.set('recents_profile', profile)

    // A registry-routed request also carries its route's `profile`; the gateway checks every
    // selector against the grant, so each read names only the profile it reads.
    if (params.has('profile')) {
      params.set('profile', profile)
    }

    const data = (await fetchPage(profile, `${url.pathname}?${params}`)) as any
    const first = rowsOf(data?.recents)
    const pageSize = PROFILE_SESSION_PAGE_CAP

    // Without cursors the gateway gives one page plus pins.
    if (
      caps.recents <= pageSize ||
      !Number.isFinite(caps.recents) ||
      pagedByCursor(data) ||
      first.length < pageSize ||
      data.recents.profiles_truncated?.[profile] === false
    ) {
      return data
    }

    const { recents } = buildSidebarSessionSliceParams(params)
    recents.delete(LIST_SYNC_PARAM)
    recents.set('include_internal', '1') // Keep the sidebar's explicit source exclusions.
    const flat = new URL(`/api/profiles/sessions?${recents}`, url)

    try {
      const tail = await readProfileSessionRows(flat, profile, caps.recents - pageSize, fetchPage, pageSize)
      const seen = new Set(first.map(profileSessionId))
      const sessions = first.concat(rowsOf(tail).filter(row => !seen.has(profileSessionId(row))))

      return {
        ...data,
        recents: { ...data.recents, sessions },
        errors: [...(errorsOf(data) ?? []), ...(errorsOf(tail) ?? [])],
        storage: { ...data.storage, ...tail.storage }
      }
    } catch (error) {
      return { ...data, errors: [...(errorsOf(data) ?? []), { profile, error: errorMessage(error) }] }
    }
  })

  const rows: Record<(typeof SIDEBAR_SLICES)[number], unknown[]> = { recents: [], cron: [], messaging: [] }
  const truncated: Record<string, boolean> = {}
  const usage: Record<string, unknown> = {}
  const messagingTotals: Record<string, unknown> = {}
  const errors: SessionScanError[] = []
  const storage: Record<string, unknown> = {}
  const failed: SessionScanError[] = []
  let messagingTotal = 0
  let contributed = false

  for (const read of reads) {
    if ('error' in read) {
      errors.push({ profile: read.profile, error: read.error })
      failed.push({ profile: read.profile, error: read.error })

      continue
    }

    const data = read.data
    Object.assign(storage, data?.storage)
    errors.push(...(errorsOf(data) ?? []))

    // A failed slice has no `sessions` key: the profile's scan failed, it is not empty.
    if (data?.recents?.failed) {
      failed.push(...(errorsOf(data.recents) ?? [{ profile: read.profile, error: '' }]))

      continue
    }

    for (const err of Object.entries(data?.profiles_failed ?? {})) {
      failed.push({ profile: err[0], error: String((err[1] as any)?.error ?? '') })
    }

    for (const key of SIDEBAR_SLICES) {
      rows[key].push(...rowsOf(data?.[key]))
    }

    contributed ||= SIDEBAR_SLICES.some(key => rowsOf(data?.[key]).length > 0)
    Object.assign(truncated, data?.recents?.profiles_truncated)
    Object.assign(usage, data?.recents?.profiles_usage)
    Object.assign(messagingTotals, data?.messaging?.profile_totals)
    messagingTotal += Number(data?.messaging?.total) || rowsOf(data?.messaging).length
  }

  const live = profiles.filter(profile => !(profile in storage))

  if (live.length && !contributed && live.every(profile => failed.some(err => err.profile === profile))) {
    const failedSlice = (extra = {}) => ({ failed: true, retry: true, errors: failed.map(err => ({ ...err })), ...extra })

    return {
      recents: failedSlice({ profiles_truncated: {}, profiles_usage: {} }),
      cron: failedSlice(),
      messaging: failedSlice({ total: 0 }),
      errors,
      storage
    }
  }

  const body: Record<string, any> = {
    recents: {
      sessions: sortedWindow(rows.recents, recencyOf, 0, caps.recents),
      profiles_truncated: truncated,
      profiles_usage: usage
    },
    cron: { sessions: sortedWindow(rows.cron, recencyOf, 0, caps.cron) },
    messaging: {
      sessions: sortedWindow(rows.messaging, recencyOf, 0, caps.messaging),
      total: messagingTotal,
      profile_totals: messagingTotals
    },
    errors,
    storage
  }

  const profilesFailed = failedProfiles(failed)

  if (Object.keys(profilesFailed).length) {
    body.profiles_failed = profilesFailed

    for (const key of SIDEBAR_SLICES) {
      body[key].profiles_failed = profilesFailed
      body[key].errors = failed.map(err => ({ ...err }))
    }
  }

  return body
}

/** An all-profiles session list (`/api/profiles/sessions` or the batched sidebar) assembled
 *  from one read per profile.
 *
 *  A native gateway grant names ONE profile and the gateway refuses `all`, so a local native
 *  backend cannot answer the unified list in one request. Each profile is read with its own
 *  grant (`fetchPage` scopes the path to it) and merged the way the backend merges its own
 *  per-profile scans: recency order, pinned back-fill, per-profile totals, and a profile that
 *  cannot be read reported as a failed profile rather than as an empty one. */
export async function fetchAllProfilesSessionsPerProfile(
  path: string,
  profiles: readonly string[],
  fetchPage: FetchProfilePage
): Promise<unknown> {
  const url = new URL(path, 'http://desktop.local')

  return url.pathname.replace(/\/+$/, '') === '/api/profiles/sessions/sidebar'
    ? allProfilesSidebar(url, profiles, fetchPage)
    : allProfilesSessionList(url, profiles, fetchPage)
}

/** Cross-profile reads the gateway builds by scanning every profile: the all-profiles project
 *  tree, the PR scan and the cron job list. The renderer asks for the first two only for the
 *  all-profiles view, so a `profile` already on their path is the route's own scope, not a
 *  selector; the cron list is cross-profile only when it names `all` or no profile. The
 *  per-profile reads carry their own scope and are made with `profileScoped`. */
export function isAllProfilesAggregateRequest(method: string | undefined, path: string | undefined): boolean {
  if (!path) {
    return false
  }

  let url: URL

  try {
    url = new URL(path, 'http://desktop.local')
  } catch {
    return false
  }

  const pathname = url.pathname.replace(/\/+$/, '')
  const verb = (method || 'GET').toUpperCase()

  return (
    (verb === 'GET' && pathname === '/api/profiles/projects/tree') ||
    (verb === 'POST' && pathname === '/api/profiles/sessions/pull-requests') ||
    (verb === 'GET' && pathname === '/api/cron/jobs' && (url.searchParams.get('profile') || 'all').trim().toLowerCase() === 'all')
  )
}

function mergeTreeById(into: Map<string, any>, entries: any[], childKey: string): void {
  for (const entry of entries) {
    const existing = into.get(entry.id)

    if (!existing) {
      into.set(entry.id, entry)

      continue
    }

    if (childKey === 'sessions') {
      existing.sessions = [...(existing.sessions ?? []), ...(entry.sessions ?? [])]
    } else {
      const children = new Map<string, any>((existing[childKey] ?? []).map((child: any) => [child.id, child]))
      mergeTreeById(children, entry[childKey] ?? [], 'sessions')
      existing[childKey] = [...children.values()]
    }

    if ('sessionCount' in existing) {
      existing.sessionCount = (existing.sessionCount || 0) + (entry.sessionCount || 0)
    }
  }
}

// One folder's group from a second profile folded into the first: repos/groups by id, totals added,
// the newest activity and the newest previews across both.
function mergeProjectInto(existing: any, project: any, previewLimit: number) {
  const repos = new Map<string, any>((existing.repos ?? []).map((repo: any) => [repo.id, repo]))
  mergeTreeById(repos, project.repos ?? [], 'groups')
  existing.repos = [...repos.values()]

  for (const total of ['sessionCount', 'totalTokens', 'totalCostUsd']) {
    existing[total] = (existing[total] || 0) + (project[total] || 0)
  }

  existing.lastActive = Math.max(existing.lastActive || 0, project.lastActive || 0)
  existing.previewSessions = [...(existing.previewSessions ?? []), ...(project.previewSessions ?? [])]
    .sort((a, b) => recencyOf(b) - recencyOf(a))
    .slice(0, previewLimit)
}

// The gateway's own cross-profile merge (`_merge_profile_tree`), keyed by the folder key each
// per-profile read reports: one group per folder, a declared project wins over another
// profile's auto entry, totals add up, and the previews are the newest across profiles.
function mergeProfileProjectTrees(reads: ProfileRead[], previewLimit: number) {
  const merged = new Map<string, any>()
  const scopedSessionIds: unknown[] = []
  const errors: SessionScanError[] = []

  for (const read of reads) {
    if ('error' in read) {
      errors.push({ profile: read.profile, error: read.error })

      continue
    }

    scopedSessionIds.push(...(Array.isArray(read.data?.scoped_session_ids) ? read.data.scoped_session_ids : []))
    errors.push(...(errorsOf(read.data) ?? []))

    for (const incoming of Array.isArray(read.data?.projects) ? read.data.projects : []) {
      let project = incoming
      const key = String(project.mergeKey ?? project.path ?? project.id)
      let existing = merged.get(key)

      if (!existing) {
        merged.set(key, project)

        continue
      }

      if (existing.isAuto && !project.isAuto) {
        ;[existing, project] = [project, existing]
        merged.set(key, existing)
      }

      // Archived in one profile only: the folder is still in use in the other.
      if (!project.inArchivedProject) {
        delete existing.inArchivedProject
      }

      if (project.linkedCwds) {
        existing.linkedCwds = [...new Set([...(existing.linkedCwds ?? []), ...project.linkedCwds])]
      }

      mergeProjectInto(existing, project, previewLimit)
    }
  }

  const projects = [...merged.values()].sort((a, b) => (b.lastActive || 0) - (a.lastActive || 0))

  return { projects, active_id: null, scoped_session_ids: scopedSessionIds, errors }
}

function mergeProfilePullRequests(reads: ProfileRead[]) {
  const pullRequests: Record<string, unknown> = {}
  let scanned: unknown[] = []

  // Profile order, like the gateway's scan: a later profile's match wins.
  for (const read of reads) {
    if (!('error' in read)) {
      Object.assign(pullRequests, read.data?.pull_requests)
      scanned = Array.isArray(read.data?.scanned) ? read.data.scanned : scanned
    }
  }

  // `scanned` lets the caller stop asking about an id. An unread profile scanned nothing, so
  // only the ids that did resolve are settled.
  return {
    pull_requests: pullRequests,
    scanned: reads.some(read => 'error' in read) ? Object.keys(pullRequests) : scanned
  }
}

// The gateway's own cross-profile list (`_list_cron_jobs_sync`): a job copied into a second
// profile is listed once, the default profile's copy winning, and a job without an id is never
// folded. With `include_errors`, as in the gateway's own list, a profile that cannot be read is named
// and each profile's copy is its own row.
function mergeProfileCronJobs(reads: ProfileRead[], includeErrors: boolean) {
  const byId = new Map<string, any>()
  const unkeyed: unknown[] = []
  const errors: SessionScanError[] = []

  for (const read of reads) {
    if ('error' in read) {
      errors.push({ profile: read.profile, error: read.error })

      continue
    }

    if (!Array.isArray(read.data)) {
      continue
    }

    for (const job of read.data) {
      if (!job || typeof job !== 'object') {
        continue
      }

      const id = job.id || job.job_id

      if (!id || id === 'unknown') {
        unkeyed.push(job)

        continue
      }

      const key = includeErrors ? `${read.profile}\0${id}` : id
      const existing = byId.get(key)

      if (!existing || (job.is_default_profile && !existing.is_default_profile)) {
        byId.set(key, job)
      }
    }
  }

  const jobs = [...byId.values(), ...unkeyed]

  return includeErrors ? { jobs, errors } : jobs
}

/** The all-profiles project tree, PR scan or cron list, assembled from one read per profile.
 *
 *  A native gateway grant names ONE profile, so each profile is read with its own grant
 *  (`fetchProfile` gets the path scoped to it). A profile that cannot be read is reported in
 *  `errors`; when none can be read the call fails, as the single request would have. */
export async function fetchAllProfilesAggregatePerProfile(
  path: string,
  profiles: readonly string[],
  fetchProfile: FetchProfilePage
): Promise<unknown> {
  const url = new URL(path, 'http://desktop.local')

  const reads = await readEachProfile(profiles, profile => {
    const params = new URLSearchParams(url.searchParams)
    params.set('profile', profile)
    params.delete('include_errors')

    return fetchProfile(profile, `${url.pathname}?${params}`)
  })

  if (!reads.some(read => !('error' in read))) {
    throw new Error(reads.map(read => ('error' in read ? `${read.profile}: ${read.error}` : '')).join('; ') || 'No profiles to read')
  }

  const pathname = url.pathname.replace(/\/+$/, '')

  if (pathname === '/api/profiles/projects/tree') {
    return mergeProfileProjectTrees(reads, Math.max(0, Number(url.searchParams.get('preview_limit') ?? 3) || 0))
  }

  if (pathname === '/api/cron/jobs') {
    return mergeProfileCronJobs(reads, url.searchParams.get('include_errors') === 'true')
  }

  return mergeProfilePullRequests(reads)
}

/** Which registry connection the primary session aggregate reads: the registry id stamped on a
 *  remote primary's descriptor, or this device when the descriptor is a local backend. A remote
 *  primary with no registry id (`HERMES_DESKTOP_REMOTE_URL`) or an unreadable descriptor is
 *  `null`: its rows stay untagged rather than being sent to a local backend that lacks them.
 *  `resolve` must be passive, so a sidebar refresh never spawns or dials for it. */
export async function primaryAggregateConnectionId(resolve: () => Promise<unknown>): Promise<null | string> {
  try {
    const descriptor = (await resolve()) as { connectionId?: unknown; mode?: unknown } | null
    const connectionId = String(descriptor?.connectionId || '').trim()

    if (connectionId) {
      return connectionId
    }

    return descriptor && String(descriptor.mode || 'local') === 'local' ? 'local' : null
  } catch {
    return null
  }
}

/** Tag the primary aggregate's rows for a window on another gateway (or on none), when the primary's
 *  owner is known (see `primaryAggregateConnectionId`). Returns that owner. */
export async function tagPrimaryAggregateRows(
  data: unknown,
  resolve: () => Promise<unknown>,
  pinnedConnectionId: null | string
): Promise<null | string> {
  const owner = await primaryAggregateConnectionId(resolve)

  if (owner) {
    tagPrimarySessionRows(data, owner, pinnedConnectionId)
  }

  return owner
}

/** `fetchPrimaryProfileSessions` with its rows filed under the gateway that answered this very read. */
export async function fetchOwnedPrimarySessions(
  searchParams: URLSearchParams,
  fetchJsonForProfile: FetchJsonForProfile,
  options: { prefixForMerge?: boolean; aggregate: OwnedAggregateFetchOptions },
  pinnedConnectionId: null | string
): Promise<{ data: ProfileSessionsResponse; owner: null | string }> {
  const data = await fetchPrimaryProfileSessions(searchParams, fetchJsonForProfile, options)

  return { data, owner: await tagPrimaryAggregateRows(data, options.aggregate.servedBy, pinnedConnectionId) }
}

/** A reply the app-wide remote gave directly (no merge): its rows are its saved machine's, not this device's, and a
 *  whole list covers that machine, so the sidebar drops a chat that is gone from it. */
export function tagAppWideResponse(
  request: { method?: string; path: string },
  connection: { connectionId?: string; source?: string },
  response: unknown,
  saved: () => readonly { id: string; kind?: string }[]
): unknown {
  const owner = connection.connectionId

  if (connection.source !== 'settings' || !owner || (request.method || 'GET').toUpperCase() !== 'GET') {
    return response
  }

  return withUncoveredConnections(request, tagRegistrySessionResponse(request.path, response, owner), saved(), owner)
}

/** A 404 raised by `fetchJson` — the shape is `404: <body>` (see fetchJson). Session lookups are a
 *  probe ladder: "not on this profile" is a normal rung outcome, not a failure. */
export function isNotFoundApiError(error: unknown): boolean {
  return /(?:^|\s)404\b/.test(String((error as { message?: unknown } | null)?.message ?? error))
}
