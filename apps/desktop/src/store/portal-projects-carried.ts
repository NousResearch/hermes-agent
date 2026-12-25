import { atom } from 'nanostores'

import type { SessionInfo } from '@/hermes'
import { Codecs, persistentAtom } from '@/lib/persisted'
import { agentSidebarKey, type AgentSidebarOwner } from '@/store/agent-sidebar-preferences'
import { sessionMatchesStoredId } from '@/store/session'
import {
  captureSessionTombstoneGenerations,
  sessionRemovalIntersected,
  type SessionTombstoneGenerationSnapshot,
  tombstoneRowIds
} from '@/store/session-removal'

export const MAX_PERSISTED_DETACHED_PER_OWNER = 50

interface CarriedPortalSession {
  agent: string
  /** The carry clock when this window last confirmed the chat's membership. */
  carriedAt: number
  row: SessionInfo
  /** Tombstone generations when it was carried: archiving or deleting the chat since then hides it,
   *  also after a refresh prunes the tombstone. */
  tombstones: SessionTombstoneGenerationSnapshot
}

/** Chats older than the `$sessions` window that a membership write in this window moved (or a
 *  persisted older detach revalidated after reload). A loaded row for the chat replaces it. */
export const $portalCarriedSessions = atom<Readonly<Record<string, CarriedPortalSession>>>({})

/** Explicitly detached older session IDs per `agentSidebarKey`, persisted across reloads so a chat
 *  removed from a project that falls past both `$sessions` and `__no_project__` page 1 can be
 *  revalidated by id after reload instead of vanishing from the sidebar. */
export const $portalDetachedSessionIds = persistentAtom<Readonly<Record<string, string[]>>>(
  'hermes.desktop.portalSidebar.detachedSessions.v1',
  {},
  Codecs.json(value => {
    if (!value || typeof value !== 'object' || Array.isArray(value)) {
      return {}
    }

    const out: Record<string, string[]> = {}

    for (const [key, ids] of Object.entries(value as Record<string, unknown>)) {
      if (!Array.isArray(ids)) {
        continue
      }

      const clean = [...new Set(ids.filter((id): id is string => typeof id === 'string' && id.trim().length > 0))].slice(
        0,
        MAX_PERSISTED_DETACHED_PER_OWNER
      )

      if (clean.length > 0) {
        out[key] = clean
      }
    }

    return out
  })
)

/** Newest Home/detached rows from `projects.tree`'s `__no_project__` node (`previewSessions`),
 *  keyed by `agentSidebarKey`, so loose/detached chats older than `$sessions` stay reachable across
 *  reloads and devices with zero extra RPCs. */
export const $portalNoProjectPreviewSessions = atom<Readonly<Record<string, SessionInfo[]>>>({})

function tagOwnedNoProjectRow(session: SessionInfo, owner: AgentSidebarOwner): SessionInfo {
  const profile = session.profile?.trim() || owner.profile || 'default'
  const connectionId = session.connection_id?.trim() || owner.connectionId || undefined

  return {
    ...session,
    profile,
    ...(connectionId ? { connection_id: connectionId } : {})
  }
}

export function setPortalNoProjectPreviewSessions(owner: AgentSidebarOwner, rows: readonly SessionInfo[]): void {
  const key = agentSidebarKey(owner)
  const seen = new Set<string>()
  const tagged: SessionInfo[] = []

  for (const row of rows) {
    if (row?.id && !seen.has(row.id)) {
      seen.add(row.id)
      tagged.push(tagOwnedNoProjectRow(row, owner))
    }
  }

  const current = $portalNoProjectPreviewSessions.get()

  if (tagged.length === 0 && !Object.hasOwn(current, key)) {
    return
  }

  $portalNoProjectPreviewSessions.set({ ...current, [key]: tagged })
}

export function dropPortalNoProjectPreviewSessions(owner: AgentSidebarOwner): void {
  const key = agentSidebarKey(owner)
  const current = $portalNoProjectPreviewSessions.get()

  if (!Object.hasOwn(current, key)) {
    return
  }

  const { [key]: _dropped, ...rest } = current
  $portalNoProjectPreviewSessions.set(rest)
}

/** Patch or evict a row in `$portalNoProjectPreviewSessions` when a membership write lands.
 *  Returns the matched row (with updated `project_id`) so callers can carry it if needed. */
export function patchPortalNoProjectPreviewSessionProjectId(
  owner: AgentSidebarOwner,
  sessionId: string,
  projectId: string | null
): SessionInfo | undefined {
  const key = agentSidebarKey(owner)
  const current = $portalNoProjectPreviewSessions.get()
  const rows = current[key]

  if (!rows?.length) {
    return undefined
  }

  let matched: SessionInfo | undefined
  const nextRows: SessionInfo[] = []

  for (const row of rows) {
    if (sessionMatchesStoredId(row, sessionId)) {
      const updated = { ...row, project_id: projectId }
      matched ??= updated

      // A chat assigned into an explicit project leaves the Home preview list.
      if (!projectId) {
        nextRows.push(updated)
      }
    } else {
      nextRows.push(row)
    }
  }

  if (matched) {
    $portalNoProjectPreviewSessions.set({ ...current, [key]: nextRows })
  }

  return matched
}

export function pruneRemovedPortalCarriedConnections(
  liveConnectionIds: ReadonlySet<string>,
  removedIds: Set<string>,
  connectionIdFromKey: (key: string) => null | string
): void {
  const current = $portalNoProjectPreviewSessions.get()
  const next: Record<string, SessionInfo[]> = {}
  let changed = false

  for (const [key, rows] of Object.entries(current)) {
    const cid = connectionIdFromKey(key)

    if (cid && !liveConnectionIds.has(cid)) {
      removedIds.add(cid)
      changed = true
      continue
    }

    next[key] = rows
  }

  if (changed) {
    $portalNoProjectPreviewSessions.set(next)
  }
}

export function persistedPortalDetachedIdsFor(
  all: Readonly<Record<string, string[]>>,
  owner: AgentSidebarOwner
): readonly string[] {
  return all[agentSidebarKey(owner)] ?? []
}

export function rememberPortalDetachedSession(owner: AgentSidebarOwner, sessionId: string): void {
  const id = sessionId.trim()

  if (!id) {
    return
  }

  const key = agentSidebarKey(owner)
  const current = $portalDetachedSessionIds.get()
  const prev = current[key] ?? []

  if (prev[0] === id) {
    return
  }

  const nextIds = [id, ...prev.filter(item => item !== id)].slice(0, MAX_PERSISTED_DETACHED_PER_OWNER)
  $portalDetachedSessionIds.set({ ...current, [key]: nextIds })
}

export function forgetPortalDetachedSessions(owner: AgentSidebarOwner, sessionIds: Iterable<string>): void {
  const drop = new Set<string>()

  for (const raw of sessionIds) {
    const id = raw?.trim()

    if (id) {
      drop.add(id)
    }
  }

  if (drop.size === 0) {
    return
  }

  const key = agentSidebarKey(owner)
  const current = $portalDetachedSessionIds.get()
  const prev = current[key]

  if (!prev?.length) {
    return
  }

  const remaining = prev.filter(id => !drop.has(id))

  if (remaining.length === prev.length) {
    return
  }

  if (remaining.length === 0) {
    const { [key]: _dropped, ...rest } = current
    $portalDetachedSessionIds.set(rest)

    return
  }

  $portalDetachedSessionIds.set({ ...current, [key]: remaining })
}

/** Orders carries against backend reads: a project list requested after a chat was carried is newer
 *  than the carried copy, one requested before it is not. */
let carryClock = 0

/** Read before requesting a project list; pass it to `reconcilePortalCarriedSessions` with the reply. */
export function portalCarryClock(): number {
  return carryClock
}

/** Bumped when an owner's carried chats are rekeyed or dropped: a write captured before then must
 *  not carry its row under the old owner, which would bring that agent back. */
const ownerEpochs = new Map<string, number>()

function bumpOwnerEpoch(owner: AgentSidebarOwner): void {
  const agent = agentSidebarKey(owner)
  ownerEpochs.set(agent, (ownerEpochs.get(agent) ?? 0) + 1)
}

/** What a membership write knows about its chat before it is sent: this owner's hydrated copy and
 *  the tombstone generations then. An archive started while the write is in flight must count. */
export interface PortalCarrySource {
  epoch: number
  row?: SessionInfo
  tombstones: SessionTombstoneGenerationSnapshot
}

export function capturePortalCarrySource(owner: AgentSidebarOwner, row: SessionInfo | undefined): PortalCarrySource {
  return { epoch: ownerEpochs.get(agentSidebarKey(owner)) ?? 0, row, tombstones: captureSessionTombstoneGenerations() }
}

/** False when the owner was renamed or deleted since the write captured `source`. */
export function portalCarrySourceIsCurrent(owner: AgentSidebarOwner, source?: PortalCarrySource): boolean {
  return !source || source.epoch === (ownerEpochs.get(agentSidebarKey(owner)) ?? 0)
}

function carriedKey(owner: AgentSidebarOwner, sessionId: string): string {
  return `${agentSidebarKey(owner)}\0${sessionId}`
}

/** The chat's entry: under its own id, or under an earlier id of its lineage after a list replaced the
 *  row with a compressed chat's new tip. */
function findCarriedKey(
  current: Readonly<Record<string, CarriedPortalSession>>,
  owner: AgentSidebarOwner,
  sessionId: string
): string {
  const key = carriedKey(owner, sessionId)
  const agent = agentSidebarKey(owner)

  if (current[key]) {
    return key
  }

  return (
    Object.entries(current).find(
      ([, entry]) => entry.agent === agent && sessionMatchesStoredId(entry.row, sessionId)
    )?.[0] ?? key
  )
}

/** Record a confirmed membership for one chat. With no loaded row, the chat's carried copy (or else
 *  `hydrated`, this owner's hydrated copy) takes `projectId`; a loaded row drops the carried copy.
 *  `tombstones` is the write's own baseline, taken before it was sent. */
export function carryPortalSession(
  owner: AgentSidebarOwner,
  sessionId: string,
  projectId: null | string,
  source: { hydrated?: SessionInfo; loaded: boolean; tombstones?: SessionTombstoneGenerationSnapshot }
): void {
  const current = $portalCarriedSessions.get()
  const key = findCarriedKey(current, owner, sessionId)
  const entry = current[key]

  if (projectId === '') {
    rememberPortalDetachedSession(owner, sessionId)
  } else {
    forgetPortalDetachedSessions(owner, [sessionId, ...(entry ? tombstoneRowIds(entry.row) : [])])
  }

  if (source.loaded) {
    if (entry) {
      const next = { ...current }
      delete next[key]
      $portalCarriedSessions.set(next)
    }

    return
  }

  const row = entry?.row ?? source.hydrated

  if (!row) {
    return
  }

  $portalCarriedSessions.set({
    ...current,
    [key]: {
      agent: agentSidebarKey(owner),
      carriedAt: ++carryClock,
      row: { ...row, project_id: projectId },
      tombstones: entry?.tombstones ?? source.tombstones ?? captureSessionTombstoneGenerations()
    }
  })
}

/** Seed a carried entry from a backend by-id lookup after reload (or legacy detach) without
 *  overwriting a newer in-window carry or stamping `project_id` onto a legacy backend row. */
export function hydrateCarriedPortalSession(
  owner: AgentSidebarOwner,
  sessionId: string,
  row: SessionInfo,
  tombstones: SessionTombstoneGenerationSnapshot = captureSessionTombstoneGenerations()
): void {
  const current = $portalCarriedSessions.get()
  const key = findCarriedKey(current, owner, sessionId)

  if (current[key]) {
    return
  }

  $portalCarriedSessions.set({
    ...current,
    [key]: {
      agent: agentSidebarKey(owner),
      carriedAt: carryClock,
      row,
      tombstones
    }
  })
}

/** The backend stays authoritative: a project list requested at `requestedAt` or later lists a carried
 *  chat as it is now (another device may have refiled it), so its row replaces the carried copy. */
export function reconcilePortalCarriedSessions(
  owner: AgentSidebarOwner,
  rows: readonly SessionInfo[],
  requestedAt: number
): void {
  const agent = agentSidebarKey(owner)
  const current = $portalCarriedSessions.get()
  let next: Record<string, CarriedPortalSession> | undefined
  const refiledIds: string[] = []

  for (const [key, entry] of Object.entries(current)) {
    const listed =
      entry.agent === agent && entry.carriedAt <= requestedAt
        ? rows.find(row => sessionMatchesStoredId(row, key.slice(agent.length + 1)))
        : undefined

    if (listed) {
      next ??= { ...current }
      // The same owner can be listed under null or 'local'; keep the machine the row was carried with.
      next[key] = { ...entry, row: { ...listed, connection_id: entry.row.connection_id } }

      if (typeof listed.project_id === 'string' && listed.project_id !== '') {
        refiledIds.push(key.slice(agent.length + 1), ...tombstoneRowIds(listed))
      }
    }
  }

  if (next) {
    $portalCarriedSessions.set(next)
  }

  if (refiledIds.length > 0) {
    forgetPortalDetachedSessions(owner, refiledIds)
  }
}

function visibleEntries(carried: Readonly<Record<string, CarriedPortalSession>>): CarriedPortalSession[] {
  return Object.values(carried).filter(
    entry => !tombstoneRowIds(entry.row).some(id => sessionRemovalIntersected(entry.tombstones, id))
  )
}

/** The carried rows still shown: chats archived or deleted since they were carried stay out. */
export function visiblePortalCarriedRows(carried: Readonly<Record<string, CarriedPortalSession>>): SessionInfo[] {
  return visibleEntries(carried).map(entry => entry.row)
}

/** The carried rows the agent sidebar lists while `servingConnection` serves it. The sidebar files a
 *  row without a machine under the serving one, so a row is listed only where it maps to its own
 *  owner: a chat carried for this machine is not shown under a remote one. */
export function sidebarPortalCarriedRows(
  carried: Readonly<Record<string, CarriedPortalSession>>,
  servingConnection: null | string
): SessionInfo[] {
  return visibleEntries(carried)
    .filter(
      ({ agent, row }) =>
        agentSidebarKey({ connectionId: row.connection_id || servingConnection, profile: row.profile || 'default' }) ===
        agent
    )
    .map(entry => entry.row)
}

/** The `__no_project__` preview rows the agent sidebar lists while `servingConnection` serves it.
 *  Mirrors `sidebarPortalCarriedRows`: a local preview row without `connection_id` would otherwise
 *  resolve to the remote serving connection after switching machines. */
export function sidebarPortalNoProjectPreviewRows(
  previews: Readonly<Record<string, SessionInfo[]>>,
  servingConnection: null | string
): SessionInfo[] {
  const out: SessionInfo[] = []

  for (const [agent, rows] of Object.entries(previews)) {
    for (const row of rows) {
      if (
        agentSidebarKey({ connectionId: row.connection_id || servingConnection, profile: row.profile || 'default' }) ===
        agent
      ) {
        out.push(row)
      }
    }
  }

  return out
}

/** A carried chat's membership is this window's newest confirmed one, so a pin overlay's snapshot of
 *  that chat (taken before the move) keeps its pin state but takes the carried `project_id`. */
export function withPortalCarriedMembership(
  rows: readonly SessionInfo[],
  carriedRows: readonly SessionInfo[],
  keyFor: (row: SessionInfo) => string
): SessionInfo[] {
  const membership = new Map(carriedRows.map(row => [keyFor(row), row.project_id]))

  return rows.map(row => {
    const key = keyFor(row)

    return membership.has(key) ? { ...row, project_id: membership.get(key) } : row
  })
}

/** Follow a renamed profile: its carried chats move to the new agent under the new profile name, or
 *  they would bring back an agent for the old one. */
export function rekeyPortalCarriedSessions(from: AgentSidebarOwner, to: AgentSidebarOwner): void {
  bumpOwnerEpoch(from)
  dropPortalNoProjectPreviewSessions(from)
  const fromAgent = agentSidebarKey(from)
  const toAgent = agentSidebarKey(to)
  const current = $portalCarriedSessions.get()
  const next: Record<string, CarriedPortalSession> = {}
  let changed = false

  for (const [key, entry] of Object.entries(current)) {
    if (entry.agent !== fromAgent) {
      next[key] = entry

      continue
    }

    changed = true
    next[carriedKey(to, key.slice(fromAgent.length + 1))] = {
      ...entry,
      agent: toAgent,
      row: { ...entry.row, profile: to.profile }
    }
  }

  if (changed) {
    $portalCarriedSessions.set(next)
  }

  const detached = $portalDetachedSessionIds.get()

  if (Object.hasOwn(detached, fromAgent)) {
    const { [fromAgent]: moved, ...rest } = detached
    const merged = [...new Set([...(moved ?? []), ...(rest[toAgent] ?? [])])].slice(0, MAX_PERSISTED_DETACHED_PER_OWNER)
    $portalDetachedSessionIds.set(merged.length > 0 ? { ...rest, [toAgent]: merged } : rest)
  }
}

/** Drop a deleted profile's carried chats, so they bring back no agent for it. */
export function dropPortalCarriedSessions(owner: AgentSidebarOwner): void {
  bumpOwnerEpoch(owner)
  dropPortalNoProjectPreviewSessions(owner)
  const agent = agentSidebarKey(owner)
  const current = $portalCarriedSessions.get()
  const next = Object.fromEntries(Object.entries(current).filter(([, entry]) => entry.agent !== agent))

  if (Object.keys(next).length !== Object.keys(current).length) {
    $portalCarriedSessions.set(next)
  }

  const detached = $portalDetachedSessionIds.get()

  if (Object.hasOwn(detached, agent)) {
    const { [agent]: _dropped, ...rest } = detached
    $portalDetachedSessionIds.set(rest)
  }
}

/** Look up a local-only `sessionProject` filing across a compressed chat's own id, lineage ids
 *  (newest tip first), and lineage root so a rotated tip keeps its local-only project filing. */
export function explicitLocalSessionFiling(
  sessionProject: Readonly<Record<string, string>>,
  session: { _lineage_ids?: null | string[]; _lineage_root_id?: null | string; id: string }
): string | undefined {
  if (Object.hasOwn(sessionProject, session.id)) {
    return sessionProject[session.id]
  }

  if (session._lineage_ids) {
    for (let i = session._lineage_ids.length - 1; i >= 0; i -= 1) {
      const id = session._lineage_ids[i]

      if (id && Object.hasOwn(sessionProject, id)) {
        return sessionProject[id]
      }
    }
  }

  return session._lineage_root_id && Object.hasOwn(sessionProject, session._lineage_root_id)
    ? sessionProject[session._lineage_root_id]
    : undefined
}

// Unhydrated project ids mostly miss, and each miss used to scan every loaded chat. The map is
// built once per render pass and never edited afterwards, so its reference is the cache key.
const lineageOwnersByMap = new WeakMap<ReadonlyMap<string, SessionInfo>, Map<string, SessionInfo>>()

/** Lineage id -> the first loaded row (in map order) answering to it. */
function lineageOwners(allById: ReadonlyMap<string, SessionInfo>): Map<string, SessionInfo> {
  const cached = lineageOwnersByMap.get(allById)

  if (cached) {
    return cached
  }

  const owners = new Map<string, SessionInfo>()

  for (const row of allById.values()) {
    for (const alias of [row._lineage_root_id, ...(row._lineage_ids ?? [])]) {
      if (typeof alias === 'string' && !owners.has(alias)) {
        owners.set(alias, row)
      }
    }
  }

  lineageOwnersByMap.set(allById, owners)

  return owners
}

/** Resolve a session id against `allById` including compressed tips sharing `_lineage_root_id` /
 *  `_lineage_ids` so a filed root id does not double-count or miss live archive/move/pin state. */
export function findLiveSessionByIdentity(
  allById: ReadonlyMap<string, SessionInfo>,
  id: string
): SessionInfo | undefined {
  return allById.get(id) ?? lineageOwners(allById).get(id)
}

/** Persisted session IDs explicitly filed into a local-only project (`sessionProject[id] === projectId`). */
export function localFiledSessionIdsForProject(
  sessionProject: Readonly<Record<string, string>>,
  projectId: string
): string[] {
  const out: string[] = []

  for (const [id, filedTo] of Object.entries(sessionProject)) {
    if (filedTo === projectId) {
      out.push(id)
    }
  }

  return out
}

/** Count persisted local-only filed IDs that were neither attempted by hydration nor already
 *  represented in `shownRows` nor excluded by tombstone/archive/pin/move state. */
export function countUnfetchedLocalProjectIds(params: {
  attemptedIds: ReadonlySet<string>
  excludedByState: (id: string) => boolean
  projectId: string
  sessionProject: Readonly<Record<string, string>>
  shownIdentities: ReadonlySet<string>
}): number {
  const { attemptedIds, excludedByState, projectId, sessionProject, shownIdentities } = params
  let unfetched = 0

  for (const id of localFiledSessionIdsForProject(sessionProject, projectId)) {
    if (!attemptedIds.has(id) && !shownIdentities.has(id) && !excludedByState(id)) {
      unfetched += 1
    }
  }

  return unfetched
}

/** Count loaded + unhydrated candidate IDs (backend `sessionIds` or local-only `sessionProject`
 *  entries) without double-counting across compression lineages or counting excluded rows. */
export function countUnhydratedPortalProjectIds(params: {
  candidateIds: readonly string[]
  excludedByState: (id: string) => boolean
  loadedIdentities: ReadonlySet<string>
  mergedKeys: Iterable<string>
}): number {
  const { candidateIds, excludedByState, loadedIdentities, mergedKeys } = params
  const countedIds = new Set<string>(mergedKeys)

  for (const id of candidateIds) {
    if (!countedIds.has(id) && !loadedIdentities.has(id) && !excludedByState(id)) {
      countedIds.add(id)
    }
  }

  return countedIds.size
}

function sessionTimestampOf(row: Pick<SessionInfo, 'last_active' | 'started_at'>): number {
  return Number(row.last_active || row.started_at || 0)
}

function pagedTailBoundary(rows: readonly SessionInfo[]): { id: string; ts: number } | null {
  if (!rows.length) {
    return null
  }

  let tailTs = Number.POSITIVE_INFINITY
  let tailId = ''

  for (const row of rows) {
    const ts = sessionTimestampOf(row)

    if (ts < tailTs || (ts === tailTs && (!tailId || row.id < tailId))) {
      tailTs = ts
      tailId = row.id
    }
  }

  return { id: tailId, ts: tailTs }
}

function rowBelongsInPagedWindow(
  row: SessionInfo,
  backendRowIds: ReadonlySet<string>,
  tail: { id: string; ts: number } | null,
  optimisticTarget: string | null | undefined,
  projectId: string
): boolean {
  if (backendRowIds.has(row.id) || optimisticTarget === projectId || row.is_running || !tail) {
    return true
  }

  const ts = sessionTimestampOf(row)

  return ts > tail.ts || (ts === tail.ts && row.id > tail.id)
}

/** Seed live `$sessions` rows into a project view, clipping rows older than page 1's tail while
 *  paged `hasMore` is active (unless filtering). */
export function seedMergedLiveRows(params: {
  archivedIds: ReadonlySet<string>
  backendEntry: { hasMore?: boolean; sessions: SessionInfo[] | null; shelfSessions?: SessionInfo[] } | undefined
  filtering?: boolean
  loadedProjectSessions: readonly SessionInfo[]
  optimisticFor: (id: string) => string | null | undefined
  projectId: string
  removedIds: ReadonlySet<string>
}): Map<string, SessionInfo> {
  const { archivedIds, backendEntry, filtering, loadedProjectSessions, optimisticFor, projectId, removedIds } = params
  const mergedById = new Map<string, SessionInfo>()
  const clipToPagedWindow =
    !filtering &&
    backendEntry !== undefined &&
    backendEntry.sessions !== null &&
    Boolean(backendEntry.hasMore) &&
    backendEntry.sessions.length > 0
  const backendRowIds = clipToPagedWindow
    ? new Set([
        ...(backendEntry.sessions ?? []).map(row => row.id),
        ...(backendEntry.shelfSessions ?? []).map(row => row.id)
      ])
    : null
  const pageTail = clipToPagedWindow && backendEntry?.sessions ? pagedTailBoundary(backendEntry.sessions) : null

  for (const row of loadedProjectSessions) {
    if (removedIds.has(row.id) || archivedIds.has(row.id) || row.archived) {
      continue
    }

    if (backendRowIds && !rowBelongsInPagedWindow(row, backendRowIds, pageTail, optimisticFor(row.id), projectId)) {
      continue
    }

    mergedById.set(row.id, row)
  }

  return mergedById
}

/** Tag a `projects.tree` / `projects.project_sessions` row with its owner and truthful live-turn
 *  flag. Project-tree endpoints set `is_active` only for live running sessions (never the 300s
 *  activity window), so promoting it to `is_running` at this boundary preserves older gateways
 *  while preventing `session.list` rows from ever matching the Working filter (#175950). */
export function tagPortalProjectTreeSession(session: SessionInfo, owner: AgentSidebarOwner): SessionInfo {
  const profile = session.profile?.trim() || owner.profile || 'default'
  const connectionId = session.connection_id?.trim() || owner.connectionId || undefined
  const isRunning = session.is_running !== undefined ? Boolean(session.is_running) : Boolean(session.is_active)

  return {
    ...session,
    is_running: isRunning,
    profile,
    ...(connectionId ? { connection_id: connectionId } : {})
  }
}
