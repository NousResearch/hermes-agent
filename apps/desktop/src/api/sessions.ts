import { isMissingRestEndpoint, isUnroutedRestPath } from '@/lib/gateway-rpc'
import { maybeBackfillLegacySessionOwners } from '@/lib/legacy-session-owner-backfill'
import { stampRowsWithOwningConnection } from '@/lib/session-owner-stamp'
import { gatewayReauthAsError } from '@/lib/with-timeout'
import {
  pageHonorsLatestOrder,
  recordTranscriptTail,
  type TranscriptTailCaptureSink
} from '@/store/transcript-tail'
import type {
  PaginatedSessions,
  ProjectMembershipEdit,
  SessionInfo,
  SessionMessage,
  SessionMessageResponse,
  SessionMessagesResponse,
  SessionSearchResponse
} from '@/types/hermes'

import {
  createSessionMutationClient,
  isPinOnlySessionMutationPayload,
  type SessionMutationIdentity,
  type SessionMutationOptions,
  type SessionMutationSnapshot,
  STALE_PRECONDITION_RETRIES
} from '../../../shared/src/session-http-mutations'

import {
  ambientOwnerConnectionId,
  capabilityScoped,
  connectionScoped,
  getApiRequestConnection,
  getApiRequestProfile,
  hermesApi,
  type ProfileScope,
  profileScoped,
  sessionMutationOwnerPin,
  sessionReadOwnerPin
} from './client'
import { requireHistoryReads } from './history-reads'
import { forgetLocateSupport } from './locate-sessions'
import { withBooleanFlags } from './session-flags'

const SESSION_LIST_REQUEST_TIMEOUT_MS = 60_000
// The sidebar waits for this read: another machine gets the budget the merged list gives it.
const OTHER_MACHINE_LIST_TIMEOUT_MS = 10_000

function sessionScoped(scope?: ProfileScope): { connectionId?: string; profile?: string } {
  if (scope === undefined || scope === null) {
    return {}
  }

  // Session reads keep the ambient dial default (main's background): the
  // cross-profile probe that resolves a remembered/404'd session id walks every
  // other profile (resolveStoredSession) and must not cold-start each one on the
  // pool's reserved foreground slot. The tag belongs to the scope selectors
  // (Settings, Capabilities, Messaging), not to session lookups.
  const { priority: _priority, ...scoped } = capabilityScoped(scope)

  if (typeof scope === 'object' && scope.connectionId?.trim() === 'local') {
    return { ...scoped, connectionId: 'local' }
  }

  return scoped
}

/**
 * The profile a session WRITE must name in its body. The PATCH handler reads
 * its target DB from `body.profile` alone (`_with_db(body.profile, ...)`), and
 * under multiplex-only there is no per-profile backend whose HERMES_HOME could
 * stand in for it: an unnamed owner lands the rename/pin/archive/mark-read on
 * the shared backend's own state.db. "Unnamed" therefore means "the profile I
 * am looking at", not "whatever home the backend was launched in".
 */
function sessionWriteProfile(profile?: null | string): string | undefined {
  return String(profile ?? '').trim() || getApiRequestProfile() || undefined
}

/** Request scope for a list read that names ONE profile: the named profile
 *  rides the request too, so a Bot Mode read of a bot other than the ambient
 *  profile never pairs `?profile=<ambient>` with the bot's selector (the
 *  gateway's grant check refuses the pair: 403 profile_scope_mismatch). */
function listProfileScoped(profile: string): { profile?: string } {
  const { priority: _priority, ...ambient } = profileScoped()
  const named = String(profile || '').trim()

  return named && named !== 'all' && named !== ambient.profile ? { ...ambient, profile: named } : ambient
}

function sessionScopeQuery(scope?: ProfileScope): string {
  const profile = sessionScoped(scope).profile

  return profile ? `?profile=${encodeURIComponent(profile)}` : ''
}

/**
 * The registry source a list request is pinned to, captured before it is
 * awaited: a response must never inherit the gateway selected while it was in
 * flight. An explicit `local` pin names this machine and is stamped like any
 * other source; an unpinned list rides the legacy profile door, which Electron
 * may resolve to a per-profile remote override, so its rows stay untagged —
 * the ambient `local` would misname the machine that served them.
 */
function captureListOwner(): null | string {
  // Durable half of the same ownership contract (#94724): enumeration under
  // registry topology triggers the one-shot server-side owner backfill for
  // the serving store when its owner is a single match. Fire-and-forget;
  // idempotent server-side; never blocks or fails the list that triggered it.
  maybeBackfillLegacySessionOwners()

  return getApiRequestConnection()
}

/**
 * Trim a page to its window WITHOUT discarding pinned rows.
 *
 * The list endpoints deliberately back-fill pinned conversations past their
 * LIMIT — a pin means "always reachable", so an aged-out pinned chat is
 * appended after the recency window. A plain `slice(0, limit)` throws exactly
 * those rows away again, which is why pins silently stopped rendering past
 * some count: the sidebar could only ever show the pins that happened to fall
 * inside the most-recent page.
 */
function pageWindow(sessions: SessionInfo[], limit: number): SessionInfo[] {
  if (sessions.length <= limit) {
    return sessions
  }

  // Keep up to `limit` recency rows per gateway connection (plus pinned backfill)
  // so multi-gateway all-profiles lists never evict a secondary remote machine's
  // profiles behind an active local gateway. Single-connection inputs behave
  // identically to `slice(0, limit)` + pinned backfill.
  const kept: SessionInfo[] = []
  const pinnedBackfill: SessionInfo[] = []
  const countByConn = new Map<string, number>()

  for (const session of sessions) {
    const conn = (session.connection_id ?? '').trim()
    const used = countByConn.get(conn) ?? 0

    if (used < limit) {
      countByConn.set(conn, used + 1)
      kept.push(session)
    } else if (session.pinned) {
      pinnedBackfill.push(session)
    }
  }

  return [...kept, ...pinnedBackfill]
}

export async function listSessions(
  limit = 40,
  minMessages = 0,
  archived: 'exclude' | 'include' | 'only' = 'exclude',
  order: 'created' | 'recent' = 'recent'
): Promise<PaginatedSessions> {
  const owner = captureListOwner()

  const result = await hermesApi<PaginatedSessions>({
    ...profileScoped(),
    path:
      `/api/sessions?limit=${limit}&offset=0&min_messages=${Math.max(0, minMessages)}` +
      `&archived=${archived}&order=${order}`,
    timeoutMs: SESSION_LIST_REQUEST_TIMEOUT_MS
  })

  return {
    ...result,
    sessions: pageWindow(stampRowsWithOwningConnection(result.sessions, owner, true), limit),
    offset: 0
  }
}

// Unified, read-only session list aggregated across ALL profiles. Served by the
// primary backend straight off each profile's state.db — no per-profile backend
// is spawned. Single-profile users get the same rows as listSessions(), tagged
// profile="default".
// Source scoping lets callers split the unified list into independent slices:
// recents pass `excludeSources: ['cron']`, the cron-jobs section passes
// `source: 'cron'`. Without this a burst of (always-newest) cron sessions
// consumes the whole recents page and starves real conversations.
export interface SessionSourceFilter {
  source?: string
  /** Only these sources. A backend older than the parameter ignores it, so pass `excludeSources` too. */
  sources?: string[]
  excludeSources?: string[]
  /** Read this saved machine's own list; a machine that is not connected is not dialed. */
  connectionId?: string
  /** For the sidebar, which groups chats by machine: a chat two saved connections both reach is a
   *  row of each. Without it the desktop app lists every chat once. */
  perConnection?: boolean
  /** One-shot, kanban and tool runs too; the server leaves them out of an unfiltered list. */
  includeInternal?: boolean
}

export async function listAllProfileSessions(
  limit = 40,
  minMessages = 0,
  archived: 'exclude' | 'include' | 'only' = 'exclude',
  order: 'created' | 'recent' = 'recent',
  profile: 'all' | (string & {}) = 'all',
  filter: SessionSourceFilter = {},
  offset = 0
): Promise<PaginatedSessions> {
  const ambientOwner = captureListOwner()
  const owner = filter.connectionId ?? ambientOwner
  const sourceParam = filter.source ? `&source=${encodeURIComponent(filter.source)}` : ''

  const sourcesParam = filter.sources?.length ? `&sources=${encodeURIComponent(filter.sources.join(','))}` : ''

  const excludeParam = filter.excludeSources?.length
    ? `&exclude_sources=${encodeURIComponent(filter.excludeSources.join(','))}`
    : ''

  const perConnectionParam = filter.perConnection ? '&per_connection=1' : ''
  const internalParam = filter.includeInternal ? '&include_internal=1' : ''

  const result = await hermesApi<PaginatedSessions>({
    ...(filter.connectionId
      ? { connectionId: filter.connectionId, passive: true, profile }
      : listProfileScoped(profile)),
    path:
      `/api/profiles/sessions?limit=${limit}&offset=${Math.max(0, offset)}&min_messages=${Math.max(0, minMessages)}` +
      `&archived=${archived}&order=${order}&profile=${encodeURIComponent(profile)}${sourceParam}${sourcesParam}${excludeParam}${perConnectionParam}${internalParam}`,
    timeoutMs: filter.connectionId ? OTHER_MACHINE_LIST_TIMEOUT_MS : SESSION_LIST_REQUEST_TIMEOUT_MS
  })

  return {
    ...result,
    sessions: pageWindow(stampRowsWithOwningConnection(result.sessions, owner, true), limit),
    offset: Math.max(0, offset)
  }
}

// Batched sidebar slices in one request: recents (scoped to the active profile),
// cron, and messaging. The backend opens each profile's state.db once and runs
// all three filtered queries, replacing three separate listAllProfileSessions
// calls that each reopened + re-counted every profile DB per refresh. Electron
// splices remote profiles per slice (see interceptSessionRequestForRemote).
export interface SidebarSessionSlice {
  sessions: SessionInfo[]
  /** Per-profile "the window came back full, more rows exist on disk" flags —
   *  what pagination needs, without a COUNT(*) per profile DB per refresh. */
  profiles_truncated?: Record<string, boolean>
  /** Per-profile tokens and spend over every session, not just this window.
   *  Absent from the legacy per-slice endpoint, which has no aggregate. */
  profiles_usage?: Record<string, { cost_usd: number; sessions?: number; tokens: number }>
  /** This slice is a failed load, not a successful empty session list. */
  failed?: boolean
  /** Ask the sidebar to offer Retry instead of rendering "No sessions yet". */
  retry?: boolean
  /** Profiles whose scan failed while a sibling profile still returned rows. */
  profiles_failed?: Record<string, { failed?: boolean; retry?: boolean; error?: string }>
  /** Profiles whose scan for THIS slice failed. Batched `/sidebar` stamps the
   *  same profile errors on every slice (one DB open). Legacy per-slice calls
   *  stamp only the slice that actually failed, so a cron I/O error cannot
   *  carry-forward recents. */
  errors?: Array<{ connection_id?: string; profile: string; error: string }>
  /** Saved gateways this slice holds no rows from (see `PaginatedSessions.uncovered_connections`). */
  uncovered_connections?: string[]
  /** See `PaginatedSessions.unread_agents`. */
  unread_agents?: PaginatedSessions['unread_agents']
  /** Chats per profile. When the answer spans machines, `agent_totals` has each machine's own (`''`:
   *  the one its untagged rows are from) and this adds up the names they share. */
  profile_totals?: Record<string, number>
  agent_totals?: Record<string, Record<string, number>>
}

/** Which profiles filled their per-profile window in a returned page. The
 *  legacy per-slice endpoint doesn't report this, so derive it from the rows:
 *  a profile at (or over) the cap still has more on disk. Pinned rows count
 *  like any other: they occupy LIMIT slots, and a short list has nothing past
 *  the page for the pin back-fill to add, so pins cannot fake a full page
 *  (#81484). */
function profilesTruncatedFrom(sessions: SessionInfo[], cap: number): Record<string, boolean> {
  const counts = new Map<string, number>()

  for (const session of sessions) {
    const key = session.profile || 'default'

    counts.set(key, (counts.get(key) ?? 0) + 1)
  }

  return Object.fromEntries([...counts].map(([name, count]) => [name, count >= cap]))
}

export interface SidebarSessionsResponse {
  recents: SidebarSessionSlice
  cron: SidebarSessionSlice
  messaging: SidebarSessionSlice
  errors?: Array<{ connection_id?: string; profile: string; error: string }>
  /** Profiles that failed while another profile's rows are still in the slices. */
  profiles_failed?: Record<string, { failed?: boolean; retry?: boolean; error?: string }>
  /** `{profile: 'corrupt'}` for each profile whose state.db the backend has found
   *  structurally damaged. Absent from older backends. */
  storage?: Record<string, 'corrupt'>
}

export interface SidebarSessionsRequest {
  recentsProfile: 'all' | (string & {})
  recentsLimit: number
  recentsExclude: string[]
  cronLimit: number
  messagingLimit: number
  /** The platforms to list; an older backend goes by `messagingExclude` alone. */
  messagingSources?: string[]
  messagingExclude: string[]
}

// The batched /sidebar endpoint shipped later than the per-slice route, so a
// newer desktop can meet an older backend that 404s it ("No such API
// endpoint"). Endpoint-missing is a capability signal, not a transient
// failure: remember it and serve every subsequent refresh straight from the
// three proven per-slice calls instead of re-probing a known-dead route once
// per turn/broadcast. It is a fact about ONE backend, so it is keyed by the
// connection the request rode: a gateway pick re-scopes requests in place
// (no reload, no list wipe), and the next gateway may well have the route.
// Keyed at request time, a late 404 from the gateway just left still lands on
// that gateway, not on the one now in front.
const sidebarBatchEndpointMissing = new Set<string>()

// A Settings apply can re-point a connection id at a different backend, so it
// forgets every remembered capability and re-probes.
export function resetSidebarBatchCapability() {
  forgetLocateSupport()
  sidebarBatchEndpointMissing.clear()
}

// Compatibility fallback: reassemble the three sidebar slices from the
// per-slice endpoint, mirroring the batched route's semantics (min_messages=1,
// archived excluded, recency order; every slice scoped to the caller's profile).
// Rides the same Electron remote-splice
// interception as the pre-batching desktop, so remote profiles stay correct.
async function listSidebarSessionsLegacy(req: SidebarSessionsRequest): Promise<SidebarSessionsResponse> {
  const [recents, cron, messaging] = await Promise.all([
    listAllProfileSessions(req.recentsLimit, 1, 'exclude', 'recent', req.recentsProfile, {
      excludeSources: req.recentsExclude,
      perConnection: true
    }),
    listAllProfileSessions(req.cronLimit, 1, 'exclude', 'recent', req.recentsProfile, { source: 'cron', perConnection: true }),
    listAllProfileSessions(req.messagingLimit, 1, 'exclude', 'recent', req.recentsProfile, {
      sources: req.messagingSources,
      excludeSources: req.messagingExclude,
      perConnection: true
    })
  ])

  const recentsErrors = recents.errors ?? []
  const cronErrors = cron.errors ?? []
  const messagingErrors = messaging.errors ?? []

  const storage = { ...recents.storage, ...cron.storage, ...messaging.storage }

  const response: SidebarSessionsResponse = {
    recents: {
      profiles_truncated: profilesTruncatedFrom(recents.sessions, req.recentsLimit),
      profile_totals: recents.profile_totals,
      agent_totals: recents.agent_totals,
      sessions: recents.sessions,
      ...(recentsErrors.length ? { errors: recentsErrors } : {}),
      ...(recents.uncovered_connections ? { uncovered_connections: recents.uncovered_connections } : {}),
      ...(recents.unread_agents ? { unread_agents: recents.unread_agents } : {})
    },
    cron: {
      sessions: cron.sessions,
      ...(cronErrors.length ? { errors: cronErrors } : {}),
      ...(cron.uncovered_connections ? { uncovered_connections: cron.uncovered_connections } : {}),
      ...(cron.unread_agents ? { unread_agents: cron.unread_agents } : {})
    },
    messaging: {
      profile_totals: messaging.profile_totals,
      agent_totals: messaging.agent_totals,
      sessions: messaging.sessions,
      ...(messagingErrors.length ? { errors: messagingErrors } : {}),
      ...(messaging.uncovered_connections ? { uncovered_connections: messaging.uncovered_connections } : {}),
      ...(messaging.unread_agents ? { unread_agents: messaging.unread_agents } : {})
    }
  }

  if (Object.keys(storage).length > 0) {
    response.storage = storage
  }

  return response
}

/** The PR each of these sessions opened, recovered from its own transcript —
 *  for sessions whose recorded branch can't answer (they started on trunk and
 *  did the work in a worktree). Also returns every id it looked at, so the
 *  caller can remember a miss and never ask again. */
export function scanSessionPullRequests(
  ids: string[]
): Promise<{ pull_requests: Record<string, { number: number; url: string }>; scanned: string[] }> {
  return hermesApi<{
    pull_requests: Record<string, { number: number; url: string }>
    scanned: string[]
  }>({
    path: '/api/profiles/sessions/pull-requests',
    method: 'POST',
    body: { ids }
  })
}

export async function listSidebarSessions(req: SidebarSessionsRequest): Promise<SidebarSessionsResponse> {
  const capabilityKey = getApiRequestConnection() ?? ''

  if (sidebarBatchEndpointMissing.has(capabilityKey)) {
    return listSidebarSessionsLegacy(req)
  }

  const owner = captureListOwner()

  const params = new URLSearchParams({
    recents_profile: req.recentsProfile,
    recents_limit: String(Math.max(1, req.recentsLimit)),
    cron_limit: String(Math.max(1, req.cronLimit)),
    messaging_limit: String(Math.max(1, req.messagingLimit))
  })

  if (req.recentsExclude.length) {
    params.set('recents_exclude', req.recentsExclude.join(','))
  }

  if (req.messagingExclude.length) {
    params.set('messaging_exclude', req.messagingExclude.join(','))
  }

  if (req.messagingSources?.length) {
    params.set('messaging_sources', req.messagingSources.join(','))
  }

  let result: SidebarSessionsResponse

  try {
    result = await hermesApi<SidebarSessionsResponse>({
      ...listProfileScoped(req.recentsProfile),
      path: `/api/profiles/sessions/sidebar?${params.toString()}`,
      timeoutMs: SESSION_LIST_REQUEST_TIMEOUT_MS
    })
  } catch (err) {
    // Safe to read a 404 as route-missing here: this GET has no path params,
    // so it cannot 404 on a bad id.
    if (!isMissingRestEndpoint(err)) {
      throw err
    }

    // Older backend without the batched route (desktop/runtime version skew).
    sidebarBatchEndpointMissing.add(capabilityKey)

    return listSidebarSessionsLegacy(req)
  }

  const sliceErrors = (slice?: SidebarSessionSlice) =>
    slice?.errors?.length ? slice.errors : result.errors?.length ? result.errors : undefined
  const recentsErrors = sliceErrors(result.recents)
  const cronErrors = sliceErrors(result.cron)
  const messagingErrors = sliceErrors(result.messaging)

  return {
    recents: {
      ...result.recents,
      sessions: stampRowsWithOwningConnection(result.recents?.sessions ?? [], owner, true),
      ...(recentsErrors ? { errors: recentsErrors } : {})
    },
    cron: {
      ...result.cron,
      sessions: stampRowsWithOwningConnection(result.cron?.sessions ?? [], owner, true),
      ...(cronErrors ? { errors: cronErrors } : {})
    },
    messaging: {
      ...result.messaging,
      sessions: stampRowsWithOwningConnection(result.messaging?.sessions ?? [], owner, true),
      ...(messagingErrors ? { errors: messagingErrors } : {})
    },
    errors: result.errors,
    profiles_failed: result.profiles_failed,
    storage: result.storage
  }
}

const runSessionMutation = createSessionMutationClient()

class MissingMutationSnapshotRoute extends Error {}

/** Run one fenced session edit. The fencing protocol is a backend capability: an older
 *  standalone runtime has no snapshot route and keeps its base write. Only that route-level
 *  verdict on the read, before any write was attempted, selects it; a session/profile 404,
 *  refusal, conflict, timeout or failed write keeps the canonical CAS path and its retained
 *  identity. */
export function mutateSessionFenced<T>(
  key: string,
  read: () => Promise<SessionMutationSnapshot>,
  send: (identity: Partial<SessionMutationIdentity>) => Promise<T>,
  options: SessionMutationOptions = {}
): Promise<T> {
  return runSessionMutation(
    key,
    () =>
      read().catch(error => {
        // The prepared read is shared by equal concurrent edits; its verdict must
        // travel with that rejection, rather than one caller's local closure.
        if (isUnroutedRestPath(error)) {
          throw new MissingMutationSnapshotRoute(String(error), { cause: error })
        }

        throw error
      }),
    send,
    options
  ).catch(error => {
    if (!(error instanceof MissingMutationSnapshotRoute)) {
      throw error
    }

    return send({})
  })
}

function sessionMutationScope(id: string, profile?: ProfileScope) {
  const pinned = Boolean(profile && typeof profile === 'object' && profile.pinnedRoute)

  return {
    connectionId: pinned
      ? ((profile as { connectionId?: null | string }).connectionId ?? null)
      : getApiRequestConnection(),
    ...sessionScoped(profile),
    ...sessionMutationOwnerPin(id, profile)
  }
}

export async function mutateSessionHttp<T>(
  id: string,
  method: 'DELETE' | 'PATCH',
  payload: Record<string, unknown>,
  profile?: ProfileScope,
  beforeSend?: (identity: Partial<SessionMutationIdentity>) => void,
  revalidate?: () => Promise<void>,
  after?: Promise<unknown>,
  options: SessionMutationOptions = {}
): Promise<T> {
  // Null is the window's v1 route (its primary, local or remote); defaulting it to
  // the registry's 'local' source would pin a remote primary's edits to this machine.
  const scope = sessionMutationScope(id, profile)
  const path = `/api/sessions/${encodeURIComponent(id)}`
  const query = new URLSearchParams(scope.profile ? { profile: scope.profile } : {})
  const suffix = query.size ? `?${query}` : ''
  const key = JSON.stringify([scope, id, method, payload])

  const send = async (identity: Partial<SessionMutationIdentity>) => {
    // Revalidation may read the row after the fenced snapshot. Any newer edit
    // then conflicts instead of becoming part of a stale destructive decision.
    if (revalidate) {
      await revalidate()
    }

    beforeSend?.(identity)

    if (method === 'DELETE') {
      const params = new URLSearchParams(query)

      // A DELETE has no body: its options (`keep_pinned`) and the fence identity ride the query.
      for (const [name, value] of Object.entries({ ...payload, ...identity })) {
        params.set(name, String(value))
      }

      return hermesApi<T>({ ...scope, path: params.size ? `${path}?${params}` : path, method })
    }

    return hermesApi<T>({
      ...scope,
      path,
      method,
      body: { ...payload, ...identity, ...(scope.profile ? { profile: scope.profile } : {}) }
    })
  }

  // Capture the complete route (including a null primary) before a queued edit waits,
  // but take its revision snapshot only once the previous save has settled.
  if (after) {
    await after
  }

  // A bare `{ pinned }` edit is idempotent, so a stale fence is re-read and retried: pin-sync
  // repaints the row from the answered write, and a conflict left here would silently revert
  // the toggle on the next page. Everything else (archive carries `pinned: false` too, rename,
  // unread, delete) keeps the original contract: show the conflict, never re-fence behind the
  // user's back.
  const stalePreconditionRetries = isPinOnlySessionMutationPayload(payload) ? STALE_PRECONDITION_RETRIES : 0

  return mutateSessionFenced(
    key,
    () => hermesApi<SessionMutationSnapshot>({ ...scope, path: `${path}/mutation-snapshot${suffix}` }),
    send,
    { ...options, stalePreconditionRetries }
  )
}

export function setSessionArchived(id: string, archived: boolean, profile?: ProfileScope): Promise<{ ok: boolean }> {
  return mutateSessionHttp(
    id,
    'PATCH',
    { archived, ...(archived ? { pinned: false } : {}) },
    profile && typeof profile === 'object' ? profile : sessionWriteProfile(profile)
  )
}

export function setSessionPinnedRemote(
  id: string,
  pinned: boolean,
  profile?: ProfileScope,
  options?: SessionMutationOptions
): Promise<{ ok: boolean }> {
  return mutateSessionHttp(
    id,
    'PATCH',
    { pinned },
    profile && typeof profile === 'object' ? profile : sessionWriteProfile(profile),
    undefined,
    undefined,
    undefined,
    options
  )
}

export function setSessionUnreadRemote(
  id: string,
  unread: boolean,
  profile?: ProfileScope,
  after?: Promise<unknown>
): Promise<{ ok: boolean }> {
  return mutateSessionHttp(
    id,
    'PATCH',
    { unread },
    profile && typeof profile === 'object' ? profile : sessionWriteProfile(profile),
    undefined,
    undefined,
    after
  )
}

export class UnsupportedProjectMembershipError extends Error {
  constructor(message = 'Backend does not support project membership persistence') {
    super(message)
    this.name = 'UnsupportedProjectMembershipError'
  }
}

export function isInvalidProjectError(error: unknown): boolean {
  const text = error instanceof Error ? error.message : String(error ?? '')

  return /\binvalid_project\b/.test(text)
}

export function isUnsupportedProjectMembershipError(error: unknown): boolean {
  if (error instanceof UnsupportedProjectMembershipError) {
    return true
  }

  if (isInvalidProjectError(error)) {
    return false
  }

  const text = error instanceof Error ? error.message : String(error ?? '')

  return isMissingRestEndpoint(error) || /\binvalid_params\b/.test(text)
}

export interface SessionProjectMembershipResult {
  ok: boolean
  project_id?: null | string
  project_membership?: ProjectMembershipEdit
  revision?: number
}

export function getSessionMutationSnapshot(id: string, profile?: ProfileScope): Promise<SessionMutationSnapshot> {
  const scope = sessionMutationScope(id, profile)
  const query = new URLSearchParams(scope.profile ? { profile: scope.profile } : {})
  const suffix = query.size ? `?${query}` : ''

  return hermesApi<SessionMutationSnapshot>({
    ...scope,
    path: `/api/sessions/${encodeURIComponent(id)}/mutation-snapshot${suffix}`
  })
}

export async function setSessionProjectMembershipRemote(
  id: string,
  membership: ProjectMembershipEdit,
  profile?: ProfileScope,
  options?: { identity?: SessionMutationIdentity }
): Promise<SessionProjectMembershipResult> {
  const resolvedProfile = profile && typeof profile === 'object' ? profile : sessionWriteProfile(profile)
  let response: SessionProjectMembershipResult

  if (options?.identity) {
    const scope = { connectionId: getApiRequestConnection(), ...sessionScoped(resolvedProfile) }
    response = await hermesApi<SessionProjectMembershipResult>({
      ...scope,
      path: `/api/sessions/${encodeURIComponent(id)}`,
      method: 'PATCH',
      body: {
        project_membership: membership,
        ...options.identity,
        ...(scope.profile ? { profile: scope.profile } : {})
      }
    })
  } else {
    response = await mutateSessionHttp<SessionProjectMembershipResult>(
      id,
      'PATCH',
      { project_membership: membership },
      resolvedProfile
    )
  }

  if (!response || !('project_id' in response || 'project_membership' in response)) {
    throw new UnsupportedProjectMembershipError()
  }

  return response
}

// Full-text search over one profile's sessions. Pass the profile the caller is
// showing: an unscoped request lands on the primary backend, which searches
// its launch profile's state.db whatever profile the sidebar is on. `null`
// asks the primary on purpose; omitted follows the ambient request profile.
export function searchSessions(query: string, profile?: null | string): Promise<SessionSearchResponse> {
  const scope = profileScoped(profile)
  const suffix = scope.profile ? `&profile=${encodeURIComponent(scope.profile)}` : ''

  return hermesApi<SessionSearchResponse>({
    ...scope,
    path: `/api/sessions/search?q=${encodeURIComponent(query)}${suffix}`
  })
}

// Resolves a single session row by id on one backend (the active profile, or
// the given `profile`). The backend resolves exact ids and unique prefixes and
// 404s when the id isn't on that profile — so a cheap by-id lookup replaces the
// cross-profile list scan when locating an unknown id's owner.
export async function getSession(id: string, profile?: ProfileScope): Promise<SessionInfo> {
  // Pin the read to the session's OWNER connection (#125372): the ambient dial
  // 404s on the wrong backend whenever two connections expose a same-named
  // profile.
  const scope = { ...sessionScoped(profile), ...sessionReadOwnerPin(id, profile) }
  const suffix = scope.profile ? `?profile=${encodeURIComponent(scope.profile)}` : ''

  const row = await hermesApi<SessionInfo>({
    ...scope,
    path: `/api/sessions/${encodeURIComponent(id)}${suffix}`
  }).catch(error => {
    throw gatewayReauthAsError(error)
  })

  return withBooleanFlags(row)
}

// Reads another profile's transcript. For a remote profile Electron reroutes
// this GET to the remote backend (which serves its own state.db); for a local
// profile the primary opens that profile's state.db via ?profile=. Omit for
// the current/default profile.
export function getSessionMessages(
  id: string,
  profile?: ProfileScope,
  page: {
    beforeCursor?: string
    limit?: number
    offset?: number
    order?: 'latest' | 'oldest'
    includeCompacted?: boolean
    omitToolOutputs?: boolean
    toolPreviewChars?: number
  } = {},
  options: { passive?: boolean } = {}
): Promise<SessionMessagesResponse> {
  const query = new URLSearchParams()

  // Owner connection pin (#125372) — see getSession.
  const sessionScope = { ...sessionScoped(profile), ...sessionReadOwnerPin(id, profile) }

  if (sessionScope.profile) {
    query.set('profile', sessionScope.profile)
  }

  if (page.limit !== undefined) {
    query.set('limit', String(page.limit))
  }

  if (page.offset !== undefined && !page.beforeCursor) {
    query.set('offset', String(page.offset))
  }

  if (page.order) {
    query.set('order', page.order)
  }

  if (page.includeCompacted !== undefined) {
    query.set('include_compacted', String(page.includeCompacted))
  }

  if (page.toolPreviewChars !== undefined && page.toolPreviewChars > 0) {
    query.set('tool_preview_chars', String(page.toolPreviewChars))
  }

  if (page.omitToolOutputs) {
    query.set('omit_tool_outputs', 'true')
  }

  if (page.beforeCursor) {
    query.set('before_cursor', page.beforeCursor)
  }

  const suffix = query.size ? `?${query.toString()}` : ''

  return hermesApi<SessionMessagesResponse>({
    ...sessionScope,
    path: `/api/sessions/${encodeURIComponent(id)}/messages${suffix}`,
    ...(options.passive ? { passive: true } : {})
  }).catch(error => {
    throw gatewayReauthAsError(error)
  })
}

/**
 * Fetch one display-visible message row with its full, untruncated body.
 * Used when the user expands or copies a tool output that arrived as a 2 KB preview.
 */
export function getSessionMessage(
  id: string,
  messageId: number,
  profile?: ProfileScope
): Promise<SessionMessageResponse> {
  const query = new URLSearchParams()
  const sessionScope = { ...sessionScoped(profile), ...sessionReadOwnerPin(id, profile) }

  if (sessionScope.profile) {
    query.set('profile', sessionScope.profile)
  }

  const suffix = query.size ? `?${query.toString()}` : ''

  return hermesApi<SessionMessageResponse>({
    ...sessionScope,
    path: `/api/sessions/${encodeURIComponent(id)}/messages/${messageId}${suffix}`
  })
}

/**
 * Opt-in preview size (chars) for long generic tool outputs on paged transcript
 * loads. Structured card tool results stay whole; truncated rows carry their
 * full size and expand on demand via `getSessionMessage`.
 */
export const TOOL_OUTPUT_PREVIEW_CHARS = 2048

/**
 * The initial hydration page: enough tail to fill the transcript window a few
 * times over, small enough that opening a long session doesn't ship (and
 * convert) hundreds of rows nobody has scrolled to. Older rows load on demand
 * via `getOlderSessionMessages` when "Show earlier" exhausts the in-memory
 * store (see app/chat/transcript-backfill).
 */
export const LATEST_SESSION_MESSAGES_LIMIT = 120

// ── Click-time / resume coalescing (HADESK-427) ─────────────────────────────
// A session switch fires the click-time prefetch, the provisional paint path,
// and the resume prefetch within the same tick. They all ask for the same
// newest page. Coalesce the in-flight read AND a just-settled response for a
// short window so the switch dispatches ONE `GET /messages` instead of two or
// three duplicates.
//
// Keyed by the EXACT resolved request route (connection, profile), the stored
// id, and passive-ness: a cross-profile probe at the same time must never
// receive another backend's page, and a passive background read must never
// satisfy a foreground read. `tailCapture` callers bypass the cache entirely —
// a tail capture must run for its own caller.
const LATEST_MESSAGES_HANDOFF_TTL_MS = 2_000
const LATEST_MESSAGES_PREFETCH_MAX = 8

interface LatestMessagesPrefetchEntry {
  at: number
  handoff: boolean
  promise: Promise<SessionMessagesResponse>
  settled: boolean
}

const latestMessagesPrefetch = new Map<string, LatestMessagesPrefetchEntry>()

function latestMessagesPrefetchKey(
  connectionId: string,
  profile: string,
  id: string,
  passive: boolean
): string {
  return JSON.stringify([connectionId, profile, id, passive])
}

function pruneLatestMessagesPrefetch(now: number): void {
  for (const [key, entry] of latestMessagesPrefetch) {
    if (entry.settled && now - entry.at > LATEST_MESSAGES_HANDOFF_TTL_MS) {
      latestMessagesPrefetch.delete(key)
    }
  }

  while (latestMessagesPrefetch.size > LATEST_MESSAGES_PREFETCH_MAX) {
    const oldest = latestMessagesPrefetch.keys().next().value

    if (oldest === undefined) {
      break
    }

    latestMessagesPrefetch.delete(oldest)
  }
}

/** Test/reset seam (also used by gateway teardown): forget every coalesced
 *  in-flight or settled click-prefetch handoff. */
export function clearLatestSessionMessagesPrefetch(): void {
  latestMessagesPrefetch.clear()
}

export function getLatestSessionMessages(
  id: string,
  profile?: ProfileScope,
  options: {
    /** Click-time producer (`seed`) or resume consumer (`consume`). A settled
     *  seed is adopted ONCE; consumer-started reads never settle into a cache. */
    handoff?: 'consume' | 'seed'
    passive?: boolean
    tailCapture?: TranscriptTailCaptureSink
  } = {}
): Promise<SessionMessagesResponse> {
  // Key pagination by the effective request owner, not the caller's spelling
  // (ambient, profile string, or explicit pin). Otherwise refreshes create
  // duplicate tail entries and "Show earlier" cannot resolve the loaded tail.
  // Capture before awaiting: the active gateway may change during the read.
  const route = { ...connectionScoped(), ...sessionScoped(profile), ...sessionReadOwnerPin(id, profile) }
  // Only the lookup key is normalized — backfill replays `route` verbatim.
  const ambientConnectionId = route.connectionId || ambientOwnerConnectionId()
  const ambientProfile = getApiRequestProfile() || 'default'
  const { tailCapture, ...requestOptions } = options
  const coalesce = !tailCapture
  const effectiveConnectionId = route.connectionId || ambientConnectionId || ''
  const effectiveProfile = route.profile || getApiRequestProfile() || 'default'
  const handoff = options.handoff
  // Only speculative click/resume reads coalesce. Normal reads must stay
  // independent: overlapping refreshes at the same owner each tail-capture
  // their own page, and a settled click handoff is adopted exactly once.
  const prefetchKey =
    coalesce && handoff !== undefined
      ? latestMessagesPrefetchKey(effectiveConnectionId, effectiveProfile, id, Boolean(options.passive))
      : null

  const recordResolvedPage = (authoritativePage: SessionMessagesResponse) => {
    // A backend that predates the `profile` field cannot name itself; its
    // untagged read landed on the ambient profile.
    const owner = {
      ...route,
      connectionId: ambientConnectionId,
      profile: route.profile || authoritativePage.profile || ambientProfile
    }

    if (tailCapture) {
      tailCapture.capture(id, authoritativePage, route, owner)

      if (authoritativePage.session_id && authoritativePage.session_id !== id) {
        tailCapture.capture(authoritativePage.session_id, authoritativePage, route, owner)
      }
    } else {
      recordTranscriptTail(id, authoritativePage, route, owner)

      if (authoritativePage.session_id && authoritativePage.session_id !== id) {
        recordTranscriptTail(authoritativePage.session_id, authoritativePage, route, owner)
      }
    }

    return authoritativePage
  }

  if (prefetchKey) {
    const now = Date.now()
    pruneLatestMessagesPrefetch(now)

    const cached = latestMessagesPrefetch.get(prefetchKey)

    if (cached) {
      if (!cached.settled) {
        // Even an in-flight join consumes the seed: once this promise settles
        // the entry must disappear, so a later read goes to the network.
        if (handoff === 'consume') {
          cached.handoff = false
        }

        return cached.promise
      }

      if (handoff === 'consume' && cached.handoff) {
        latestMessagesPrefetch.delete(prefetchKey)

        return cached.promise
      }
    }
  }

  // includeCompacted: durable display history must include rows preserved by
  // in-place compaction (active=0, compacted=1); without them the transcript
  // silently ends at the compaction boundary and earlier turns are unreachable.
  const request = getSessionMessages(
    id,
    profile,
    {
      limit: LATEST_SESSION_MESSAGES_LIMIT,
      order: 'latest',
      includeCompacted: true,
      toolPreviewChars: TOOL_OUTPUT_PREVIEW_CHARS
    },
    requestOptions
  ).then(async page => {
    // Order-echo guard. A backend built before the `order` param silently drops
    // it (FastAPI ignores unknown query params) and serves the OLDEST page
    // while still answering with a `pagination` object — so a full page looked
    // like a truncated tail and the transcript silently became its first N
    // rows, with "Show earlier" then prepending rows N..2N counted from the
    // oldest end. Only a page that echoes `order: 'latest'` may be adopted as
    // the tail; anything else is read as the complete transcript instead, which
    // is the one paging contract both backend generations honour.
    const authoritativePage = pageHonorsLatestOrder(page)
      ? page
      : await completeTranscriptForOrderlessBackend(id, profile, page, requestOptions)

    // Record the tail (and arm "Show earlier") under both the requested and
    // resolved id; callers hold either. A cached adoption re-records too.
    return recordResolvedPage(authoritativePage)
  })

  if (!prefetchKey) {
    return request
  }

  const entry: LatestMessagesPrefetchEntry = {
    at: Date.now(),
    handoff: handoff === 'seed',
    promise: request,
    settled: false
  }

  latestMessagesPrefetch.set(prefetchKey, entry)
  pruneLatestMessagesPrefetch(entry.at)

  request.then(
    () => {
      // Only a click-time handoff stays adoptable after settling; a normal
      // read must never be served stale to the next sequential caller.
      entry.settled = true
      entry.at = Date.now()

      if (!entry.handoff && latestMessagesPrefetch.get(prefetchKey)?.promise === request) {
        latestMessagesPrefetch.delete(prefetchKey)
      }
    },
    () => {
      if (latestMessagesPrefetch.get(prefetchKey)?.promise === request) {
        latestMessagesPrefetch.delete(prefetchKey)
      }
    }
  )

  return request
}

/**
 * Complete chronological transcript for a backend that did not honour
 * `order=latest` (#92508).
 *
 * A page with no `pagination` at all (the pre-paging generation) or an
 * orderless page that came back SHORT already holds every row: both were
 * served from the oldest row at offset 0. Only a full orderless page needs
 * the paged read. `getAllSessionMessages` pages with `order: 'oldest'`: the
 * newer generation honours that explicitly and the older one drops the param
 * and always paged from the start, so both return the same full history. The
 * result carries NO `pagination`, the established "this is everything" signal
 * (`tailStateFromPage`), so nothing arms a REST backfill against the wrong end
 * of the transcript.
 */
async function completeTranscriptForOrderlessBackend(
  id: string,
  profile: ProfileScope | undefined,
  page: SessionMessagesResponse,
  options: { passive?: boolean }
): Promise<SessionMessagesResponse> {
  const { pagination, ...complete } = page

  if (!pagination || page.messages.length < pagination.limit) {
    return complete
  }

  return { ...complete, messages: (await getAllSessionMessages(id, profile, options)).messages }
}

/**
 * READ-ONLY stored-transcript lookup that never routes a live session
 * (#94724 no-owner recovery). Tries the ambient/primary store first, then
 * probes every registered NON-local connection by id — a REST read of a
 * backend's own state.db is side-effect free (a miss is a plain 404, no
 * session is minted or resumed anywhere), so probing across backends is safe
 * where live routing would be a guess. Returns null when no reachable
 * backend holds the transcript.
 */
export async function fetchStoredTranscriptAcrossBackends(id: string): Promise<SessionMessagesResponse | null> {
  try {
    return await getLatestSessionMessages(id)
  } catch {
    // Not on the ambient store — probe the registered backends below.
  }

  const { $connectionsRegistry } = await import('@/store/connection-registry-state')

  const connections = ($connectionsRegistry.get()?.connections ?? []) as Array<{ id?: string }>

  for (const connection of connections) {
    const connectionId = connection.id?.trim()

    if (!connectionId || connectionId === 'local' || connectionId === getApiRequestConnection()) {
      continue
    }

    try {
      return await getLatestSessionMessages(id, { connectionId, profile: 'default' })
    } catch {
      // Not on this backend (or it is unreachable); try the next.
    }
  }

  return null
}

/**
 * One page of messages OLDER than the `offset` newest rows.
 *
 * Backend semantics (`_handle_session_messages` → `messages.read_transcript`
 * with `TranscriptRead(latest=True)`): the offset is measured back from the NEWEST message
 * and the selected page is returned in chronological order. So after a tail
 * hydration of N rows, `getOlderSessionMessages(id, profile, N)` returns the
 * page immediately preceding it, ready to prepend.
 *
 * Legacy backends without pagination support return the full transcript and
 * no `pagination` metadata — callers detect that via the missing field and
 * treat the response as the complete history (see transcript-backfill).
 */
export function getOlderSessionMessages(
  id: string,
  profile: ProfileScope,
  offset: number,
  limit: number = LATEST_SESSION_MESSAGES_LIMIT,
  beforeCursor?: string
): Promise<SessionMessagesResponse> {
  return getSessionMessages(id, profile, {
    includeCompacted: true,
    limit,
    ...(beforeCursor ? { beforeCursor } : { offset }),
    order: 'latest',
    toolPreviewChars: TOOL_OUTPUT_PREVIEW_CHARS
  })
}

/** getAllSessionMessages stopped: the transcript is over the Desktop safe-load cap. */
export class TranscriptTooLargeError extends Error {
  constructor() {
    super('Session transcript exceeds the Desktop safe-load limit; use the Web Dashboard export for this session.')
    this.name = 'TranscriptTooLargeError'
  }
}

/** `omitToolOutputs`: a text-only read. The backend leaves plain tool results out and serves larger pages; one
 *  that cannot is refused on the first page (`HistoryReadsUnsupportedError`). */
export async function getAllSessionMessages(
  id: string,
  profile?: ProfileScope,
  options: { maxJsonChars?: number; omitToolOutputs?: boolean; passive?: boolean } = {}
): Promise<SessionMessagesResponse> {
  const messages: SessionMessage[] = []
  const pageSize = options.omitToolOutputs ? 5000 : 500
  const maxJsonChars = options.maxJsonChars ?? 32_000_000
  let jsonChars = 0
  let offset = 0
  let resolvedSessionId = id

  while (true) {
    const page = await getSessionMessages(
      id,
      profile,
      {
        limit: pageSize,
        offset,
        order: 'oldest',
        includeCompacted: true,
        ...(options.omitToolOutputs ? { omitToolOutputs: true, toolPreviewChars: 1 } : {})
      },
      { passive: options.passive }
    )

    if (options.omitToolOutputs) {
      requireHistoryReads(page)
    }

    resolvedSessionId = page.session_id
    jsonChars += (JSON.stringify(page.messages) ?? '').length

    if (jsonChars > maxJsonChars) {
      throw new TranscriptTooLargeError()
    }

    messages.push(...page.messages)

    // Legacy backends ignore pagination and return the full transcript.
    if (!page.pagination || page.messages.length === 0 || page.messages.length < page.pagination.limit) {
      break
    }

    offset += page.messages.length
  }

  return { session_id: resolvedSessionId, messages }
}

export interface SessionPrunePreview {
  matched: number
  skipped_open: number
  oldest_last_active: null | number
  newest_last_active: null | number
}

/**
 * What `hermes sessions prune --older-than <days>` would delete for `profile`: a
 * read-only dry run of the dashboard route (it opens state.db read-only, so it
 * answers beside a live owner). The delete itself is the owner's `session.prune`.
 */
export function previewSessionPrune(olderThanDays: number, scope: ProfileScope): Promise<SessionPrunePreview> {
  const profile = typeof scope === 'object' && scope ? scope.profile : scope

  return window.hermesDesktop.api<SessionPrunePreview>({
    ...capabilityScoped(scope),
    path: '/api/sessions/prune',
    method: 'POST',
    body: { older_than_days: olderThanDays, dry_run: true, ...(profile ? { profile } : {}) }
  })
}

export function deleteSession(id: string, profile?: ProfileScope): Promise<{ ok: boolean }> {
  return mutateSessionHttp(id, 'DELETE', {}, profile)
}

export function renameSession(
  id: string,
  title: string,
  profile?: ProfileScope
): Promise<{ ok: boolean; title: string }> {
  return mutateSessionHttp(
    id,
    'PATCH',
    { title },
    profile && typeof profile === 'object' ? profile : sessionWriteProfile(profile)
  )
}
