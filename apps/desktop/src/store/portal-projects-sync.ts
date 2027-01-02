import {
  isDefinitiveSessionMutationRejection,
  isGatewayReauthRequired,
  LOCAL_CONNECTION_ID,
  randomUuid
} from '@hermes/shared'
import { atom } from 'nanostores'

import {
  getSession,
  getSessionMutationSnapshot,
  isInvalidProjectError,
  isUnsupportedProjectMembershipError,
  setSessionProjectMembershipRemote
} from '@/api/sessions'
import type { SidebarProjectTree } from '@/app/chat/sidebar/projects/workspace-groups'
import type { ProjectMembershipEdit, SessionInfo } from '@/hermes'
import { isMessagingSource, normalizeSessionSource } from '@/lib/session-source'
import { agentSidebarKey, type AgentSidebarOwner } from '@/store/agent-sidebar-preferences'
import {
  deltaSessionExclusionKey,
  nextDeltaFenceTick,
  recordDeltaRefreshCommit
} from '@/store/delta-refresh-watermarks'
import {
  activeGatewayConnectionId,
  gatewayRouteState,
  requestGatewayForAgent
} from '@/store/gateway'
import { backgroundReadProfile } from '@/store/gateway-ssh-home'
import { notifyError } from '@/store/notifications'
import { tellPeers } from '@/store/peer-windows'
import { scopedPinnedIdsForConnection } from '@/store/pinned-session-hints'
import { setPortalProjectTrees } from '@/store/portal-project-trees'
import {
  $portalAgentProjects,
  $portalLocalProjectSessions,
  $portalNonExplicitShelfSessions,
  $portalProjectExpanded,
  $portalProjectSessions,
  agentPortalProjectsFor,
  appendPortalProjectSessionsPage,
  applyBackendProjectTreeCounts,
  type BackendProjectRecord,
  capturePortalSyncEpoch,
  clearLegacyPortalSessionProjectEntries,
  clearPortalOptimisticSessionProject,
  createPortalProject,
  type CreatePortalProjectResult,
  deletePortalProject,
  DETACHED_PORTAL_PROJECT,
  dropPortalProjectSessions,
  isPortalOwnerRegistered,
  isPortalSyncCurrent,
  markPortalProjectSessionsStale,
  mergeBackendPortalProjects,
  moveSessionToPortalProject,
  observePortalBackendSessionsSupport,
  ownerSupportsProjectMembership,
  patchPortalProject,
  PORTAL_PROJECT_NAME_MAX,
  portalOptimisticKey,
  type PortalProject,
  type PortalProjectBackendSessions,
  portalProjectCacheKey,
  type PortalSyncEpoch,
  projectInfoToPortalProject,
  recordPortalBackendProjectSupport,
  recordPortalProjectSharingSupport,
  renamePortalProject,
  setPortalNonExplicitShelfSessions,
  setPortalOptimisticSessionProject,
  setPortalProjectExpanded,
  setPortalProjectSessionsFailed,
  setPortalProjectSessionsLoaded,
  setPortalProjectSessionsLoading,
  setPortalProjectSessionsLoadingMore,
  upsertPortalProject
} from '@/store/portal-projects'
import {
  $portalCarriedSessions,
  $portalDetachedSessionIds,
  $portalNoProjectPreviewSessions,
  capturePortalCarrySource,
  carryPortalSession,
  forgetPortalDetachedSessions,
  hydrateCarriedPortalSession,
  localFiledSessionIdsForProject,
  MAX_PERSISTED_DETACHED_PER_OWNER,
  patchPortalNoProjectPreviewSessionProjectId,
  persistedPortalDetachedIdsFor,
  portalCarryClock,
  type PortalCarrySource,
  portalCarrySourceIsCurrent,
  reconcilePortalCarriedSessions,
  setPortalNoProjectPreviewSessions,
  tagPortalProjectTreeSession,
  visiblePortalCarriedRows
} from '@/store/portal-projects-carried'
import { $activeGatewayProfile, $profilesByConnection } from '@/store/profile'
import { PROJECT_SESSIONS_PAGE_SIZE, refreshProjects, refreshProjectTree } from '@/store/projects'
import { $sessions, sessionMatchesStoredId } from '@/store/session'
import {
  $removedSessionIds,
  captureSessionTombstoneGenerations,
  sessionRemovalIntersected,
  tombstoneRowIds
} from '@/store/session-removal'

interface InFlightPortalJob {
  epoch: PortalSyncEpoch
  promise: Promise<void>
}

const SYNC_TIMEOUT_MS = 8_000
const TREE_SYNC_TIMEOUT_MS = 15_000
const inFlightSync = new Map<string, InFlightPortalJob>()
const inFlightProjectSessions = new Map<string, InFlightPortalJob>()
const inFlightProjectSessionsMore = new Map<string, InFlightPortalJob>()
// Membership writes to one chat can overlap (different targets are different mutation keys) and
// their replies can land out of order. A reply patches the row only when its revision is newer
// than the last one applied, or equal and from a newer write (identical in-flight writes share one
// mutation identity, so the backend replays one receipt to both); ending the optimistic state and
// settling the local filing wait until no newer write for that chat is in flight, and then follow
// the newest write that landed. The record lives while any write for that chat is in flight.
interface MembershipWrites {
  applied?: { generation: number; revision: number }
  /** Legacy-import writes in flight for the chat: settling waits for their replies, which may
   *  supersede the landed write. */
  importing?: number
  /** The newest landed write still to settle; `localProjectId` is its local-only filing. */
  landed?: { localProjectId?: string }
  latest: number
  pending: Set<number>
}
const membershipWrites = new Map<string, MembershipWrites>()
// A sidebar page read before a membership write landed can be merged after it and still carry the
// old `project_id`. Each confirmed write takes the next epoch; a page whose read began at an older
// epoch keeps the written value for that chat instead of reverting it.
let membershipWriteEpoch = 0
const landedMemberships = new Map<
  string,
  { epoch: number; owner: AgentSidebarOwner; projectId: string | null; sessionId: string }
>()

type MembershipWriteIdentity = NonNullable<Parameters<typeof setSessionProjectMembershipRemote>[3]>['identity']

type RowIdentityShape = {
  _lineage_ids?: null | string[]
  _lineage_root_id?: null | string
  id: string
}

function carriedPortalProjectSessionKeys(
  owner: AgentSidebarOwner,
  projectId: string,
  freshRows: readonly RowIdentityShape[],
  freshShelfRows: readonly RowIdentityShape[]
): string[] {
  const committed = $portalProjectSessions.get()[portalProjectCacheKey(owner, projectId)]?.sessions

  if (!committed?.length) {
    return []
  }

  const freshIds = new Set<string>()

  for (const row of [...freshRows, ...freshShelfRows]) {
    for (const id of tombstoneRowIds(row)) {
      if (id) {
        freshIds.add(id)
      }
    }
  }

  const excluded = new Set<string>()

  for (const row of committed) {
    const ids = tombstoneRowIds(row).filter(Boolean)

    if (ids.length === 0 || ids.some(id => freshIds.has(id))) {
      continue
    }

    for (const id of ids) {
      excluded.add(deltaSessionExclusionKey(owner, id))
    }
  }

  return [...excluded]
}

function recordPortalProjectHeadCommit(
  owner: AgentSidebarOwner,
  projectId: string,
  startedAt: number,
  freshRows: readonly RowIdentityShape[],
  freshShelfRows: readonly RowIdentityShape[]
): void {
  recordDeltaRefreshCommit({
    connectionId: owner.connectionId,
    excludedSessionKeys: carriedPortalProjectSessionKeys(owner, projectId, freshRows, freshShelfRows),
    kind: 'owner',
    profile: owner.profile,
    projectId,
    startedAt,
    target: 'portalProjects'
  })
}

function isActiveOwner(owner: AgentSidebarOwner): boolean {
  const activeConn = activeGatewayConnectionId()
  const activeProfile = ($activeGatewayProfile.get() || 'default').trim().toLowerCase()
  const ownerProfile = (owner.profile || 'default').trim().toLowerCase()

  return (owner.connectionId ?? null) === (activeConn ?? null) && ownerProfile === activeProfile
}

/** After a project write landed: the other windows, and this one's stores when it is on that agent. */
function refreshActiveProjectStores(owner: AgentSidebarOwner): void {
  tellPeers({ connectionId: owner.connectionId ?? activeGatewayConnectionId(), kind: 'projects', profile: owner.profile })

  if (!isActiveOwner(owner)) {
    return
  }

  void refreshProjects()
  void refreshProjectTree()
}

function normalizedShareConnection(connectionId: null | string): null | string {
  const trimmed = connectionId?.trim()

  return !trimmed || trimmed === 'local' ? null : trimmed
}

/** Every agent a project share change can affect on *owner*'s machine: the profiles the Desktop
 * knows for that connection plus owners already holding a Portal project cache entry. */
export function portalOwnersOnConnection(owner: AgentSidebarOwner, agents: readonly string[] = []): AgentSidebarOwner[] {
  const names = new Set(agents.map(name => name.trim()).filter(Boolean))
  const connectionId = normalizedShareConnection(owner.connectionId)
  const source = connectionId ?? LOCAL_CONNECTION_ID

  for (const profile of $profilesByConnection.get().get(source) ?? []) {
    if (profile.name?.trim()) {
      names.add(profile.name.trim())
    }
  }

  for (const key of Object.keys($portalAgentProjects.get())) {
    try {
      const parsed: unknown = JSON.parse(key)

      if (!Array.isArray(parsed) || parsed.length < 2) {
        continue
      }

      const [keyConnection, keyProfile] = parsed

      if (
        normalizedShareConnection(typeof keyConnection === 'string' ? keyConnection : null) === connectionId &&
        typeof keyProfile === 'string' &&
        keyProfile.trim()
      ) {
        names.add(keyProfile.trim())
      }
    } catch {
      // Not an agent key; ignore.
    }
  }

  names.add(owner.profile || 'default')

  return [...names].map(profile => ({ connectionId: owner.connectionId, profile }))
}

/** Re-read the project list for every agent sharing *owner*'s machine after a share/unshare. */
function refreshSharedProjectAgents(owner: AgentSidebarOwner, agents: readonly string[]): void {
  for (const affected of portalOwnersOnConnection(owner, agents)) {
    if (agentSidebarKey(affected) === agentSidebarKey(owner)) {
      refreshActiveProjectStores(owner)
    } else {
      tellPeers({ connectionId: affected.connectionId, kind: 'projects', profile: affected.profile })
    }

    void syncPortalAgentProjects(affected)
  }
}

function isOfflineOrUnsupportedRpc(err: unknown): boolean {
  const msg = err instanceof Error ? err.message : String(err ?? '')

  return /not open|not connected|timed out|connection closed|method not found|unknown method|-32601/i.test(msg)
}

export function scopeForPortalOwner(owner: AgentSidebarOwner): { connectionId?: string; profile: string } {
  const connectionId = owner.connectionId ?? activeGatewayConnectionId() ?? undefined

  return {
    ...(connectionId ? { connectionId } : {}),
    profile: owner.profile || 'default'
  }
}

export function sessionRowMatchesPortalOwner(
  row: Pick<SessionInfo, 'connection_id' | 'profile'>,
  owner: AgentSidebarOwner
): boolean {
  const ownerProfile = (owner.profile || 'default').toLowerCase()
  const rowProfile = (row.profile || 'default').toLowerCase()

  if (rowProfile !== ownerProfile) {
    return false
  }

  const rowConn = row.connection_id ?? null
  const ownerConn = owner.connectionId ?? null

  return (
    rowConn === ownerConn ||
    (ownerConn === 'local' && rowConn === null) ||
    (ownerConn === null && rowConn === 'local')
  )
}

const NON_CHAT_NO_PROJECT_SOURCES = new Set(['acp', 'cron', 'kanban', 'oneshot', 'subagent', 'tool'])

function isSidebarChatSource(source: null | string | undefined): boolean {
  const id = normalizeSessionSource(source)

  return !id || (!NON_CHAT_NO_PROJECT_SOURCES.has(id) && !isMessagingSource(id))
}

/** The filing each chat was last confirmed with this run, by {@link portalOptimisticKey}. An unsent tab is in no
 *  session list, so its filing can only be read here. */
export const $landedPortalMemberships = atom<Readonly<Record<string, null | string>>>({})

export function patchLoadedSessionProjectId(
  owner: AgentSidebarOwner,
  sessionId: string,
  projectId: string | null,
  source?: PortalCarrySource
): void {
  const key = portalOptimisticKey(owner, sessionId)
  $landedPortalMemberships.set({ ...$landedPortalMemberships.get(), [key]: projectId })
  landedMemberships.set(key, {
    epoch: ++membershipWriteEpoch,
    owner,
    projectId,
    sessionId
  })

  const current = $sessions.get()
  let changed = false
  let loaded = false
  const next = current.map(row => {
    if (sessionMatchesStoredId(row, sessionId) && sessionRowMatchesPortalOwner(row, owner)) {
      loaded = true

      if (row.project_id === projectId && Object.hasOwn(row, 'project_id')) {
        return row
      }

      changed = true

      return { ...row, project_id: projectId }
    }

    return row
  })

  if (changed) {
    $sessions.set(next)
  }

  const hydrated = patchHydratedSessionProjectId(owner, sessionId, projectId)
  const previewPatched = patchPortalNoProjectPreviewSessionProjectId(owner, sessionId, projectId)

  // A chat outside the `$sessions` window keeps its row where the move put it (a local-only project or
  // the loose list render only loaded rows), after its source project's list moves on. A write sent
  // before its owner was renamed or deleted carries nothing, even from a cache refilled since.
  if (portalCarrySourceIsCurrent(owner, source)) {
    carryPortalSession(owner, sessionId, projectId, {
      hydrated: hydrated ?? previewPatched ?? source?.row,
      loaded,
      tombstones: source?.tombstones
    })
  }
}

/** Taken before a sidebar page is requested; pass it to {@link keepLandedPortalMemberships}. */
export function captureMembershipWriteEpoch(): number {
  return membershipWriteEpoch
}

/** Give back every chat whose membership write landed after `readEpoch` the value that write
 *  confirmed: the page was read before the write and its `project_id` is the past. */
export function keepLandedPortalMemberships(rows: SessionInfo[], readEpoch: number): SessionInfo[] {
  if (readEpoch >= membershipWriteEpoch) {
    return rows
  }

  const newer = [...landedMemberships.values()].filter(write => write.epoch > readEpoch)

  if (newer.length === 0) {
    return rows
  }

  let changed = false

  const next = rows.map(row => {
    // A compressed chat's row matches writes under its root and its tip id: the newest one wins.
    let write: (typeof newer)[number] | undefined

    for (const item of newer) {
      if (
        (!write || item.epoch > write.epoch) &&
        sessionMatchesStoredId(row, item.sessionId) &&
        sessionRowMatchesPortalOwner(row, item.owner)
      ) {
        write = item
      }
    }

    if (!write || (Object.hasOwn(row, 'project_id') && row.project_id === write.projectId)) {
      return row
    }

    changed = true

    return { ...row, project_id: write.projectId }
  })

  return changed ? next : rows
}

/** Keep this owner's hydrated copies of the chat on the confirmed membership: a menu reading a chat
 *  older than the `$sessions` window would otherwise find its source list's old row. Returns the
 *  first patched copy. */
function patchHydratedSessionProjectId(
  owner: AgentSidebarOwner,
  sessionId: string,
  projectId: string | null
): SessionInfo | undefined {
  const prefix = portalProjectCacheKey(owner, '')
  const current = $portalProjectSessions.get()
  const next = { ...current }
  let patched: SessionInfo | undefined

  for (const [key, entry] of Object.entries(current)) {
    if (!key.startsWith(prefix) || !entry.sessions?.some(row => sessionMatchesStoredId(row, sessionId))) {
      continue
    }

    const sessions = entry.sessions.map(row =>
      sessionMatchesStoredId(row, sessionId) ? { ...row, project_id: projectId } : row
    )

    patched ??= sessions.find(row => sessionMatchesStoredId(row, sessionId))
    next[key] = { ...entry, sessions }
  }

  if (patched) {
    $portalProjectSessions.set(next)
  }

  return patched
}

function ownerLoadedSessions(owner: AgentSidebarOwner): SessionInfo[] {
  return $sessions.get().filter(row => sessionRowMatchesPortalOwner(row, owner))
}

/** The stored row a session menu acts on: this owner's `$sessions` row, then its carried row (an
 *  older chat this window moved), then its hydrated project lists, which reach chats older than the
 *  `$sessions` window (their `project_id` drives Undo). A menu without an owner route (the chat
 *  header and tabs) then takes any loaded row with that id; a routed lookup never borrows another
 *  owner's row. */
export function portalSessionRowFor(
  liveRows: readonly SessionInfo[],
  hydrated: Readonly<Record<string, PortalProjectBackendSessions>>,
  owner: AgentSidebarOwner,
  sessionId: string,
  options: { carried?: readonly SessionInfo[]; unrouted?: boolean } = {}
): SessionInfo | undefined {
  const ownRow = (row: SessionInfo) =>
    sessionRowMatchesPortalOwner(row, owner) && sessionMatchesStoredId(row, sessionId)

  // `$sessions` holds every profile's and machine's rows, and the same id can exist in more than one.
  const live = liveRows.find(ownRow) ?? options.carried?.find(ownRow)

  if (live) {
    return live
  }

  const prefix = portalProjectCacheKey(owner, '')
  const match = (item: SessionInfo) => item.id === sessionId || sessionMatchesStoredId(item, sessionId)

  for (const [key, entry] of Object.entries(hydrated)) {
    if (!key.startsWith(prefix)) {
      continue
    }

    const row = entry.sessions?.find(match) ?? entry.shelfSessions?.find(match)

    if (row) {
      return row
    }
  }

  for (const [key, entry] of Object.entries($portalLocalProjectSessions.get())) {
    if (!key.startsWith(prefix)) {
      continue
    }

    const hit = entry.rows.find(item => item.filedId === sessionId || match(item.row))

    if (hit) {
      return hit.row
    }
  }

  const ownerKey = agentSidebarKey(owner)
  const loosePreview = $portalNoProjectPreviewSessions.get()[ownerKey]?.find(match)

  if (loosePreview) {
    return loosePreview
  }

  const nonExplicitShelf = $portalNonExplicitShelfSessions.get()[ownerKey]?.find(match)

  if (nonExplicitShelf) {
    return nonExplicitShelf
  }

  return options.unrouted ? liveRows.find(row => sessionMatchesStoredId(row, sessionId)) : undefined
}

function membershipToStoredValue(membership: ProjectMembershipEdit): string | null {
  if (membership.state === 'assigned') {
    return membership.project_id
  }

  return membership.state === 'detached' ? DETACHED_PORTAL_PROJECT : null
}

/** Whether this window has a membership write in flight for this chat. */
export function hasPendingPortalMembershipWrite(owner: AgentSidebarOwner, sessionId: string): boolean {
  return membershipWrites.has(portalOptimisticKey(owner, sessionId))
}

/** Apply a membership write made outside this module (the legacy import) to the loaded rows, also
 *  while this window has its own write for the chat in flight: if that write is refused, the
 *  confirmed value is what shows. A write of this window that already landed is newer (it read the
 *  chat after this one committed, or this one would have been refused), so it keeps the row. */
export function applyPortalMembershipReply(
  owner: AgentSidebarOwner,
  sessionId: string,
  projectId: string | null,
  revision: number | undefined,
  source?: PortalCarrySource
): void {
  const writes = membershipWrites.get(portalOptimisticKey(owner, sessionId))
  const applied = writes?.applied

  if (applied && (typeof revision !== 'number' || revision <= applied.revision)) {
    return
  }

  // Recorded so a reply below it (a retried write replaying an older receipt) cannot repaint the
  // row. Generation 0 sorts before every write of this window, which count from 1. The import is now
  // the newest landed write, so a landed write it superseded settles no local-only filing.
  if (writes && typeof revision === 'number') {
    writes.applied = { generation: 0, revision }
    writes.landed = undefined
  }

  patchLoadedSessionProjectId(owner, sessionId, projectId, source)
}

/** Taken before a membership write is sent: a live refresh once the backend commits can drop the
 *  chat's hydrated copy before the reply lands, and an archive can start while it is in flight. */
export function capturePortalMembershipSource(owner: AgentSidebarOwner, sessionId: string): PortalCarrySource {
  return capturePortalCarrySource(owner, portalSessionRowFor([], $portalProjectSessions.get(), owner, sessionId))
}

/** The chat's local-only filing as this window's moves left it: a landed write still waiting to
 *  settle (an import reply for the chat is outstanding) decides it, since that is what the sidebar
 *  shows; otherwise the stored entry. */
function portalLocalFilingFor(owner: AgentSidebarOwner, sessionId: string): string | undefined {
  const landed = membershipWrites.get(portalOptimisticKey(owner, sessionId))?.landed

  return landed
    ? landed.localProjectId
    : agentPortalProjectsFor($portalAgentProjects.get(), owner).sessionProject[sessionId]
}

/** A chat's writes settle once no newer write of this window and no import reply is outstanding. */
function readyToSettle(writes: MembershipWrites, generation: number): boolean {
  return !writes.importing && ![...writes.pending].some(other => other > generation)
}

function releaseIdleMembershipWrites(writeKey: string, writes: MembershipWrites): void {
  if (writes.pending.size === 0 && !writes.importing) {
    membershipWrites.delete(writeKey)
  }
}

/** Run the legacy import's write and reply handling for one chat. A write of this window that ends
 *  meanwhile settles once the import's reply is applied, since that reply can supersede it. */
export async function holdPortalMembershipSettlement<T>(
  owner: AgentSidebarOwner,
  sessionId: string,
  write: () => Promise<T>
): Promise<T> {
  const writeKey = portalOptimisticKey(owner, sessionId)
  const writes = membershipWrites.get(writeKey) ?? { latest: 0, pending: new Set<number>() }
  writes.importing = (writes.importing ?? 0) + 1
  membershipWrites.set(writeKey, writes)

  try {
    return await write()
  } finally {
    writes.importing = (writes.importing ?? 1) - 1

    // Settle as the latest write would have without the import: once it is no longer pending (an
    // older write still in flight is ordered by revision when it replies).
    if (writes.latest > 0 && readyToSettle(writes, writes.latest - 1)) {
      settleMembershipWrites(owner, sessionId, writes)
    }

    releaseIdleMembershipWrites(writeKey, writes)
  }
}

/** End the optimistic state and settle the newest landed write's filing: settled legacy entries
 *  are dropped, and a local-only project (riding on an `auto` backend membership) is filed. */
function settleMembershipWrites(owner: AgentSidebarOwner, sessionId: string, writes: MembershipWrites): void {
  clearPortalOptimisticSessionProject(owner, sessionId)

  if (!writes.landed) {
    return
  }

  clearLegacyPortalSessionProjectEntries(owner, [sessionId])

  if (writes.landed.localProjectId) {
    moveSessionToPortalProject(owner, sessionId, writes.landed.localProjectId)
  }

  writes.landed = undefined
}

/** Persist a metadata-only project membership edit (`PATCH /api/sessions/{id}`) without touching `cwd`.
 *  `localProjectId` files the chat in that local-only project once the (`auto`) write lands, and is
 *  what the sidebar shows while it is in flight. */
export async function persistPortalSessionMembership(
  owner: AgentSidebarOwner,
  sessionId: string,
  membership: ProjectMembershipEdit,
  localProjectId?: string,
  identity?: MembershipWriteIdentity
): Promise<boolean> {
  return (await writePortalSessionMembership(owner, sessionId, membership, localProjectId, identity)) === 'landed'
}

/** `refused`: the backend definitively rejected the write. `unknown`: it failed in a way (timeout,
 *  lost reply) that may have come after the write committed. */
type MembershipWriteOutcome = 'landed' | 'refused' | 'unknown'

async function writePortalSessionMembership(
  owner: AgentSidebarOwner,
  sessionId: string,
  membership: ProjectMembershipEdit,
  localProjectId?: string,
  identity?: MembershipWriteIdentity
): Promise<MembershipWriteOutcome> {
  const optimistic = membershipToStoredValue(membership)
  const writeKey = portalOptimisticKey(owner, sessionId)
  const writes = membershipWrites.get(writeKey) ?? { latest: 0, pending: new Set<number>() }
  const generation = ++writes.latest
  const newerWritePending = () => [...writes.pending].some(other => other > generation)
  writes.pending.add(generation)
  membershipWrites.set(writeKey, writes)
  setPortalOptimisticSessionProject(owner, sessionId, localProjectId ?? optimistic)

  if (membership.state === 'assigned') {
    setPortalProjectExpanded(membership.project_id, true)
  }

  const carrySource = capturePortalMembershipSource(owner, sessionId)

  try {
    const res = await setSessionProjectMembershipRemote(
      sessionId,
      membership,
      scopeForPortalOwner(owner),
      ...(identity ? [{ identity }] : [])
    )
    recordPortalBackendProjectSupport(owner, true)
    const confirmed = Object.hasOwn(res, 'project_id') ? (res.project_id ?? null) : optimistic
    const { applied } = writes

    const fresh =
      typeof res.revision === 'number'
        ? !applied ||
          res.revision > applied.revision ||
          (res.revision === applied.revision && generation > applied.generation)
        : !newerWritePending()

    if (fresh) {
      if (typeof res.revision === 'number') {
        writes.applied = { generation, revision: res.revision }
      }

      writes.landed = { localProjectId }
      patchLoadedSessionProjectId(owner, sessionId, confirmed, carrySource)
    }

    if (readyToSettle(writes, generation)) {
      settleMembershipWrites(owner, sessionId, writes)
    }

    void syncPortalAgentProjects(owner)
    refreshActiveProjectStores(owner)

    return 'landed'
  } catch (err) {
    if (readyToSettle(writes, generation)) {
      settleMembershipWrites(owner, sessionId, writes)
    }

    if (isUnsupportedProjectMembershipError(err)) {
      recordPortalBackendProjectSupport(owner, false)
    }

    if (isInvalidProjectError(err)) {
      notifyError(err, 'Project no longer exists or is archived')
    } else {
      notifyError(err, 'Could not update chat project')
    }

    return isDefinitiveSessionMutationRejection(err) ? 'refused' : 'unknown'
  } finally {
    writes.pending.delete(generation)
    releaseIdleMembershipWrites(writeKey, writes)
  }
}

/** Owner-routed `session.workspace.move`: updates the backend session's workspace `cwd` directly
 *  on the owning machine/profile without depending on the active gateway's `$projectTree`. */
export async function moveWorkspaceSession(owner: AgentSidebarOwner, sessionId: string, cwd: string): Promise<void> {
  await requestGatewayForAgent(
    owner.connectionId,
    owner.profile,
    'session.workspace.move',
    { cwd, profile: owner.profile, session_key: sessionId },
    SYNC_TIMEOUT_MS,
    undefined,
    { spawnPriority: 'foreground' }
  )

  $sessions.set(
    $sessions.get().map(row =>
      sessionMatchesStoredId(row, sessionId) &&
      (row.connection_id ?? null) === (owner.connectionId ?? null) &&
      (row.profile || 'default').toLowerCase() === (owner.profile || 'default').toLowerCase()
        ? { ...row, cwd }
        : row
    )
  )
  refreshActiveProjectStores(owner)
}
function flattenProjectTreeSessions(project: SidebarProjectTree, owner: AgentSidebarOwner): SessionInfo[] {
  const seen = new Map<string, SessionInfo>()

  for (const repo of project.repos ?? []) {
    for (const group of repo.groups ?? []) {
      for (const row of group.sessions ?? []) {
        if (row?.id && !seen.has(row.id)) {
          seen.set(row.id, tagPortalProjectTreeSession(row, owner))
        }
      }
    }
  }

  return [...seen.values()].sort(
    (a, b) => Number(b.last_active || b.started_at || 0) - Number(a.last_active || a.started_at || 0)
  )
}

async function agentSupportsProjectSessionsPaging(connectionId: null | string, profile: string): Promise<boolean> {
  const { gateway } = gatewayRouteState?.(connectionId, backgroundReadProfile(connectionId, profile)) ?? { gateway: null }

  if (!gateway) {
    return false
  }

  await gateway.waitForCapabilities?.()

  return gateway.projectSessionsPaging === true
}

/** Run a refresh that asks for pages where the agent's gateway has them. With no gateway known for the agent it cannot
 *  tell and asks without. The refresh itself finds the gateway, unless its connection is opened just for it, so run
 *  it once more when that gateway pages. */
async function refreshAgainOnceGatewayPages(
  owner: AgentSidebarOwner,
  syncEpoch: PortalSyncEpoch,
  refresh: () => Promise<void>
): Promise<void> {
  const known = Boolean(gatewayRouteState?.(owner.connectionId, backgroundReadProfile(owner.connectionId, owner.profile))?.gateway)
  await refresh()

  if (
    !known &&
    isPortalSyncCurrent(owner, syncEpoch) &&
    (await agentSupportsProjectSessionsPaging(owner.connectionId, owner.profile))
  ) {
    await refresh()
  }
}

function dropTombstonedPortalRows(
  rows: SessionInfo[],
  removalSnapshot: ReturnType<typeof captureSessionTombstoneGenerations>
): SessionInfo[] {
  const tombstones = $removedSessionIds.get()

  return rows.filter(
    row => !tombstoneRowIds(row).some(id => tombstones.has(id) || sessionRemovalIntersected(removalSnapshot, id))
  )
}

/** Fetch the session list (or first 25-row page on S4 gateways) for one backend project from its
 *  owning `(connectionId, profile)`. Never reads the active gateway's unscoped `$projectTree`. */
export function fetchPortalProjectSessions(
  owner: AgentSidebarOwner,
  projectId: string,
  options: { force?: boolean } = {}
): Promise<void> {
  if (!isPortalOwnerRegistered(owner)) {
    return Promise.resolve()
  }

  const key = portalProjectCacheKey(owner, projectId)
  const existing = inFlightProjectSessions.get(key)

  if (existing && isPortalSyncCurrent(owner, existing.epoch)) {
    return existing.promise
  }

  const cached = $portalProjectSessions.get()[key]

  if (!options.force && cached?.sessions !== null && cached?.sessions !== undefined) {
    return Promise.resolve()
  }

  setPortalProjectSessionsLoading(owner, projectId, true)
  const syncEpoch = capturePortalSyncEpoch(owner)

  const load = async () => {
    const requestedAt = portalCarryClock()
    const removalSnapshot = captureSessionTombstoneGenerations()
    const paged = (await agentSupportsProjectSessionsPaging?.(owner.connectionId, owner.profile)) === true
    const pinnedIds = paged ? scopedPinnedIdsForConnection(owner.connectionId) : []
    const params = paged
      ? {
          limit: PROJECT_SESSIONS_PAGE_SIZE,
          profile: owner.profile,
          project_id: projectId,
          ...(pinnedIds.length ? { pinned_ids: pinnedIds } : {})
        }
      : { profile: owner.profile, project_id: projectId }
    const fetchStartedAt = nextDeltaFenceTick()

    const payload = await requestGatewayForAgent<{ project?: SidebarProjectTree | null }>(
      owner.connectionId,
      owner.profile,
      'projects.project_sessions',
      params,
      TREE_SYNC_TIMEOUT_MS
    )

    if (!isPortalSyncCurrent(owner, syncEpoch)) {
      return
    }

    const node = payload?.project ?? null

    if (node) {
      setPortalProjectTrees(owner, [node], true)
    }

    const rows = dropTombstonedPortalRows(node ? flattenProjectTreeSessions(node, owner) : [], removalSnapshot)
    const shelfRows = dropTombstonedPortalRows(
      (node?.shelfSessions ?? []).map(row => tagPortalProjectTreeSession(row, owner)),
      removalSnapshot
    )
    const sessionIds = node?.sessionIds?.length ? node.sessionIds.filter(Boolean) : rows.map(row => row.id)
    const sessionCount =
      typeof node?.sessionCount === 'number' && Number.isFinite(node.sessionCount)
        ? Math.max(rows.length, node.sessionCount)
        : rows.length
    const isPagedNode = typeof node?.hasMore === 'boolean'

    observePortalBackendSessionsSupport(owner, [...rows, ...shelfRows])
    setPortalProjectSessionsLoaded(
      owner,
      projectId,
      rows,
      sessionIds,
      sessionCount,
      isPagedNode
        ? {
            hasMore: Boolean(node?.hasMore),
            nextCursor: node?.nextCursor ?? null,
            removalSnapshot,
            shelfSessions: shelfRows
          }
        : undefined
    )
    recordPortalProjectHeadCommit(owner, projectId, fetchStartedAt, rows, shelfRows)
    reconcilePortalCarriedSessions(owner, [...rows, ...shelfRows], requestedAt)
  }

  const loadOrFail = () =>
    load().catch(() => {
      if (isPortalSyncCurrent(owner, syncEpoch)) {
        setPortalProjectSessionsFailed(owner, projectId)
      }
    })

  const job = refreshAgainOnceGatewayPages(owner, syncEpoch, loadOrFail).finally(() => {
    if (inFlightProjectSessions.get(key)?.promise === job) {
      inFlightProjectSessions.delete(key)
    }
  })

  inFlightProjectSessions.set(key, { epoch: syncEpoch, promise: job })

  return job
}

/** Fetch the next 25 older chats for a paged backend project and append without duplicates. */
export function loadMorePortalProjectSessions(owner: AgentSidebarOwner, projectId: string): Promise<void> {
  if (!isPortalOwnerRegistered(owner)) {
    return Promise.resolve()
  }

  const key = portalProjectCacheKey(owner, projectId)
  const existing = inFlightProjectSessionsMore.get(key)

  if (existing && isPortalSyncCurrent(owner, existing.epoch)) {
    return existing.promise
  }

  const epoch = capturePortalSyncEpoch(owner)

  const job = (async () => {
    // A refresh can move the page's start meanwhile: ask from the new one, at most twice. Load older stays after that.
    for (let asked = 0; asked < 3; asked += 1) {
      if (await appendOlderPortalPage(owner, projectId)) {
        return
      }
    }
  })().finally(() => {
    if (inFlightProjectSessionsMore.get(key)?.promise === job) {
      inFlightProjectSessionsMore.delete(key)
    }
  })

  inFlightProjectSessionsMore.set(key, { epoch, promise: job })

  return job
}

/** One request of `loadMorePortalProjectSessions`; false when a refresh outdated its answer. */
async function appendOlderPortalPage(owner: AgentSidebarOwner, projectId: string): Promise<boolean> {
  const cached = $portalProjectSessions.get()[portalProjectCacheKey(owner, projectId)]

  if (!cached?.hasMore || !cached.nextCursor) {
    return true
  }

  const cursor = cached.nextCursor
  setPortalProjectSessionsLoadingMore(owner, projectId, true)
  const requestedAt = portalCarryClock()
  const removalSnapshot = captureSessionTombstoneGenerations()
  const syncEpoch = capturePortalSyncEpoch(owner)

  return requestGatewayForAgent<{ project?: SidebarProjectTree | null }>(
    owner.connectionId,
    owner.profile,
    'projects.project_sessions',
    {
      cursor,
      limit: PROJECT_SESSIONS_PAGE_SIZE,
      profile: owner.profile,
      project_id: projectId
    },
    TREE_SYNC_TIMEOUT_MS
  )
    .then(payload => {
      if (!isPortalSyncCurrent(owner, syncEpoch)) {
        return true
      }

      const node = payload?.project ?? null
      const pageRows = dropTombstonedPortalRows(node ? flattenProjectTreeSessions(node, owner) : [], removalSnapshot)
      const sessionIds = node?.sessionIds?.length ? node.sessionIds.filter(Boolean) : pageRows.map(row => row.id)
      const sessionCount =
        typeof node?.sessionCount === 'number' && Number.isFinite(node.sessionCount)
          ? node.sessionCount
          : cached.sessionCount

      observePortalBackendSessionsSupport(owner, pageRows)
      const applied = appendPortalProjectSessionsPage(owner, projectId, pageRows, {
        expectedCursor: cursor,
        hasMore: Boolean(node?.hasMore),
        nextCursor: node?.nextCursor ?? null,
        removalSnapshot,
        sessionCount,
        sessionIds
      })

      if (applied) {
        reconcilePortalCarriedSessions(owner, pageRows, requestedAt)
      }

      return applied
    })
    .catch(() => {
      if (isPortalSyncCurrent(owner, syncEpoch)) {
        setPortalProjectSessionsLoadingMore(owner, projectId, false)
      }

      return true
    })
}

/** Pull backend `projects.db` projects AND authoritative `projects.tree` counts/membership for an agent.
 *  Deduplicates concurrent requests per agent and degrades quietly when offline or on older backends. */
export function syncPortalAgentProjects(owner: AgentSidebarOwner): Promise<void> {
  if (!isPortalOwnerRegistered(owner)) {
    return Promise.resolve()
  }

  const key = agentSidebarKey(owner)
  const existing = inFlightSync.get(key)

  if (existing && isPortalSyncCurrent(owner, existing.epoch)) {
    return existing.promise
  }

  const syncEpoch = capturePortalSyncEpoch(owner)

  const pull = async () => {
    const removalSnapshot = captureSessionTombstoneGenerations()
    const paged = (await agentSupportsProjectSessionsPaging?.(owner.connectionId, owner.profile)) === true
    const pinnedIds = paged ? scopedPinnedIdsForConnection(owner.connectionId) : []
    const treeParams = paged
      ? {
          per_project_limit: PROJECT_SESSIONS_PAGE_SIZE,
          profile: owner.profile,
          ...(pinnedIds.length ? { pinned_ids: pinnedIds } : {})
        }
      : { preview_limit: 3, profile: owner.profile }
    const treeFetchStartedAt = nextDeltaFenceTick()
    const treeMembershipEpoch = captureMembershipWriteEpoch()
    const treeCarryClock = portalCarryClock()

    const [listResult, treeResult] = await Promise.allSettled([
      requestGatewayForAgent<{ projects?: BackendProjectRecord[] }>(
        owner.connectionId,
        owner.profile,
        'projects.list',
        { profile: owner.profile },
        SYNC_TIMEOUT_MS
      ),
      requestGatewayForAgent<{ projects?: SidebarProjectTree[] }>(
        owner.connectionId,
        owner.profile,
        'projects.tree',
        treeParams,
        TREE_SYNC_TIMEOUT_MS
      )
    ])

    if (!isPortalSyncCurrent(owner, syncEpoch)) {
      return
    }

    if (listResult.status === 'fulfilled') {
      const projects = listResult.value?.projects ?? []
      mergeBackendPortalProjects(owner, projects)
      if (projects.some(project => Array.isArray(project.agents))) {
        recordPortalProjectSharingSupport(owner, true)
      }
    }

    if (treeResult.status === 'fulfilled') {
      const allNodes = treeResult.value?.projects ?? []
      const previewRows = allNodes.flatMap(node => [...(node.previewSessions ?? []), ...(node.shelfSessions ?? [])])
      observePortalBackendSessionsSupport(owner, previewRows)
      const explicit = allNodes.filter(node => !node.isAuto && !node.isNoProject)
      setPortalProjectTrees(owner, explicit)
      const nonExplicitShelf = dropTombstonedPortalRows(
        allNodes
          .filter(node => node.isAuto || node.isNoProject)
          .flatMap(node => [
            // The shelf leaves out the page's own rows, and an auto-detected repository keeps no page here:
            // without these, the running flag of its newest chats is lost.
            ...(node.isAuto ? (node.previewSessions ?? []).filter(row => row.is_running ?? row.is_active) : []),
            ...(node.shelfSessions ?? [])
          ]),
        removalSnapshot
      )
      setPortalNonExplicitShelfSessions(owner, nonExplicitShelf)
      const noProjectPreview = keepLandedPortalMemberships(
        dropTombstonedPortalRows(
          allNodes
            .filter(node => node.isNoProject)
            .flatMap(node => node.previewSessions ?? [])
            .filter(row => !row.archived && !row.hidden && isSidebarChatSource(row.source)),
          removalSnapshot
        ),
        treeMembershipEpoch
      )
      setPortalNoProjectPreviewSessions(owner, noProjectPreview)
      if (previewRows.length > 0) {
        reconcilePortalCarriedSessions(owner, previewRows, treeCarryClock)
      }
      recordDeltaRefreshCommit({
        connectionId: owner.connectionId,
        kind: 'owner',
        profile: owner.profile,
        projectId: '__no_project__',
        startedAt: treeFetchStartedAt,
        target: 'portalProjects'
      })
      const changedHydratedIds = applyBackendProjectTreeCounts(owner, explicit, removalSnapshot)

      for (const node of explicit) {
        if (node.id && typeof node.hasMore === 'boolean') {
          recordPortalProjectHeadCommit(
            owner,
            node.id,
            treeFetchStartedAt,
            node.previewSessions ?? [],
            node.shelfSessions ?? []
          )
        }
      }
      const expanded = $portalProjectExpanded.get()

      for (const projectId of changedHydratedIds) {
        if (expanded[projectId]) {
          void fetchPortalProjectSessions(owner, projectId, { force: true })
        } else {
          markPortalProjectSessionsStale(owner, projectId)
        }
      }
    }

    void fetchDetachedPortalSessions(owner)
  }

  const job = refreshAgainOnceGatewayPages(owner, syncEpoch, pull).finally(() => {
    if (inFlightSync.get(key)?.promise === job) {
      inFlightSync.delete(key)
    }
  })

  inFlightSync.set(key, { epoch: syncEpoch, promise: job })

  return job
}

/** After a change notice: a pull already running may have read before the change, so let it finish and pull again. */
export async function syncChangedPortalAgentProjects(owner: AgentSidebarOwner): Promise<void> {
  await inFlightSync.get(agentSidebarKey(owner))?.promise.catch(() => undefined)
  await syncPortalAgentProjects(owner)
}

export interface CreateSyncedProjectOptions {
  folder?: string | null
  moveSessionId?: string
  agents?: readonly string[]
}

/** Create a project backed by `projects.db` (supports both folder-less and folder-backed projects).
 *  Falls back to local persistence if the backend is unavailable. */
// A timeout or lost reply may come after the backend committed the move, or before anything was
// sent: read the chat's stored membership to tell. If that read fails too, count the chat as not
// moved, so Undo never writes over a filing this move may not have changed.
async function chatStayedOut(
  owner: AgentSidebarOwner,
  sessionId: string,
  projectId: string,
  outcome: MembershipWriteOutcome
): Promise<boolean> {
  if (outcome !== 'unknown') {
    return outcome === 'refused'
  }

  try {
    const snapshot = await getSessionMutationSnapshot(sessionId, scopeForPortalOwner(owner))

    return snapshot.project_id !== projectId
  } catch {
    return true
  }
}

/** `moveRefused`: the chat was not moved into the new project (the backend rejected the assignment,
 *  or after an ambiguous failure the chat is not stored in the new project). */
export interface CreatePortalProjectSyncedResult extends CreatePortalProjectResult {
  moveRefused?: boolean
}

export async function createPortalProjectSynced(
  owner: AgentSidebarOwner,
  rawName: string,
  options: CreateSyncedProjectOptions = {}
): Promise<CreatePortalProjectSyncedResult | null> {
  const name = rawName.trim()

  if (!name || name.length > PORTAL_PROJECT_NAME_MAX) {
    return null
  }

  const folder = options.folder?.trim() || null
  const agents = [...new Set((options.agents ?? []).map(agent => agent.trim()).filter(Boolean))]

  try {
    const res = await requestGatewayForAgent<{ project?: BackendProjectRecord | null }>(
      owner.connectionId,
      owner.profile,
      'projects.create',
      {
        folders: folder ? [folder] : [],
        name,
        ...(folder ? { primary_path: folder } : {}),
        ...(agents.length ? { agents } : {}),
        profile: owner.profile
      },
      SYNC_TIMEOUT_MS,
      undefined,
      { spawnPriority: 'foreground' }
    )

    if (res?.project) {
      const mapped = projectInfoToPortalProject(res.project)
      const backendCapable = ownerSupportsProjectMembership(owner, ownerLoadedSessions(owner))

      if (options.moveSessionId && backendCapable) {
        // The chat's filing before the move, for Undo (a local-only project rides on `auto`).
        const previousProjectId = portalLocalFilingFor(owner, options.moveSessionId)

        const result = { ...upsertPortalProject(owner, mapped), previousProjectId }

        if (agents.length > 0) {
          recordPortalProjectSharingSupport(owner, true)
        }

        if (agents.length > 1) {
          refreshSharedProjectAgents(owner, agents)
        }

        // Resolve (and so offer Undo) only once the assignment has landed: an Undo racing it on the
        // same revision could lose and leave the chat filed in the project Undo deleted. A refused
        // assignment is reported by the write itself.
        const outcome = await writePortalSessionMembership(owner, options.moveSessionId, {
          project_id: mapped.id,
          state: 'assigned'
        })

        refreshActiveProjectStores(owner)

        return (await chatStayedOut(owner, options.moveSessionId, mapped.id, outcome))
          ? { ...result, moveRefused: true }
          : result
      }

      const result = upsertPortalProject(owner, mapped, options.moveSessionId)

      if (agents.length > 0) {
        recordPortalProjectSharingSupport(owner, true)
      }

      if (agents.length > 1) {
        refreshSharedProjectAgents(owner, agents)
      }

      if (options.moveSessionId && mapped.path) {
        void moveWorkspaceSession(owner, options.moveSessionId, mapped.path).catch(err =>
          notifyError(err, 'Could not move chat folder')
        )
      }

      refreshActiveProjectStores(owner)

      return result
    }
  } catch (err) {
    if (!isOfflineOrUnsupportedRpc(err)) {
      notifyError(err, 'Could not create project')

      return null
    }
  }

  return createPortalProject(owner, name, options.moveSessionId, folder)
}

export interface PortalDeleteRestoreMove {
  sessionId: string
  previousProjectId?: string
  previousProjectPath?: string | null
  previousStoredProjectId?: string | null
  backendSupported?: boolean
}

export function deletePortalProjectSynced(
  owner: AgentSidebarOwner,
  project: Pick<PortalProject, 'agents' | 'backend' | 'id'>,
  restoreMove?: PortalDeleteRestoreMove
): void {
  const backendCapable =
    restoreMove?.backendSupported ?? ownerSupportsProjectMembership(owner, ownerLoadedSessions(owner))

  // A chat moved out of a local-only project returns to it: its backend membership was auto.
  const previousProject = restoreMove?.previousProjectId
    ? agentPortalProjectsFor($portalAgentProjects.get(), owner).projects.find(
        candidate => candidate.id === restoreMove.previousProjectId
      )
    : undefined

  deletePortalProject(owner, project.id, backendCapable ? undefined : restoreMove)
  dropPortalProjectSessions(owner, project.id)

  if (restoreMove && backendCapable) {
    void restorePortalSessionMembershipSynced(owner, restoreMove.sessionId, {
      backendSupported: true,
      fallbackProject: previousProject ?? null,
      storedProjectId: restoreMove.previousStoredProjectId
    })
  } else if (restoreMove?.previousProjectPath) {
    void moveWorkspaceSession(owner, restoreMove.sessionId, restoreMove.previousProjectPath).catch(() => {})
  }

  if (!project.backend) {
    return
  }

  const sharedAgents = project.agents ?? []

  void requestGatewayForAgent(
    owner.connectionId,
    owner.profile,
    'projects.delete',
    { id: project.id, profile: owner.profile },
    SYNC_TIMEOUT_MS,
    undefined,
    { spawnPriority: 'foreground' }
  )
    .then(() => {
      refreshActiveProjectStores(owner)

      if (sharedAgents.length > 1) {
        refreshSharedProjectAgents(owner, sharedAgents)
      }
    })
    .catch(err => {
      notifyError(err, 'Could not delete project')
      void syncPortalAgentProjects(owner)
    })
}

export function renamePortalProjectSynced(
  owner: AgentSidebarOwner,
  project: Pick<PortalProject, 'agents' | 'backend' | 'id'>,
  rawName: string
): boolean {
  const ok = renamePortalProject(owner, project.id, rawName)

  if (!ok || !project.backend) {
    return ok
  }

  const sharedAgents = project.agents ?? []

  void requestGatewayForAgent(
    owner.connectionId,
    owner.profile,
    'projects.update',
    { id: project.id, name: rawName.trim(), profile: owner.profile },
    SYNC_TIMEOUT_MS,
    undefined,
    { spawnPriority: 'foreground' }
  )
    .then(() => {
      refreshActiveProjectStores(owner)

      if (sharedAgents.length > 1) {
        refreshSharedProjectAgents(owner, sharedAgents)
      }
    })
    .catch(err => {
      notifyError(err, 'Could not rename project', { durationMs: 0 })
      void syncPortalAgentProjects(owner)
    })

  return true
}

export function setPortalProjectAppearanceSynced(
  owner: AgentSidebarOwner,
  project: Pick<PortalProject, 'agents' | 'backend' | 'id'>,
  patch: { color?: null | string; icon?: null | string }
): void {
  patchPortalProject(owner, project.id, patch)

  if (!project.backend) {
    return
  }

  const sharedAgents = project.agents ?? []

  void requestGatewayForAgent(
    owner.connectionId,
    owner.profile,
    'projects.update',
    {
      id: project.id,
      profile: owner.profile,
      ...(patch.color !== undefined ? { color: patch.color ?? '' } : {}),
      ...(patch.icon !== undefined ? { icon: patch.icon ?? '' } : {})
    },
    SYNC_TIMEOUT_MS,
    undefined,
    { spawnPriority: 'foreground' }
  )
    .then(() => {
      refreshActiveProjectStores(owner)

      if (sharedAgents.length > 1) {
        refreshSharedProjectAgents(owner, sharedAgents)
      }
    })
    .catch(err => {
      notifyError(err, 'Could not update project appearance')
      void syncPortalAgentProjects(owner)
    })
}

export function setPortalProjectAgentsSynced(
  owner: AgentSidebarOwner,
  project: Pick<PortalProject, 'agents' | 'backend' | 'id'>,
  agents: readonly string[]
): void {
  const nextAgents = [...new Set(agents.map(agent => agent.trim()).filter(Boolean))]

  if (!project.backend || nextAgents.length === 0) {
    return
  }

  const sharingAgents = [...new Set([...(project.agents ?? []), ...nextAgents])]
  const ownerProfile = owner.profile.trim().toLowerCase()

  patchPortalProject(owner, project.id, { agents: nextAgents })

  if (!nextAgents.some(agent => agent.trim().toLowerCase() === ownerProfile)) {
    deletePortalProject(owner, project.id)
    dropPortalProjectSessions(owner, project.id)
  }

  void requestGatewayForAgent(
    owner.connectionId,
    owner.profile,
    'projects.set_agents',
    { agents: nextAgents, id: project.id, profile: owner.profile },
    SYNC_TIMEOUT_MS,
    undefined,
    { spawnPriority: 'foreground' }
  )
    .then(() => {
      recordPortalProjectSharingSupport(owner, true)
      refreshSharedProjectAgents(owner, sharingAgents)
    })
    .catch(err => {
      notifyError(err, 'Could not update project sharing', { durationMs: 0 })
      void syncPortalAgentProjects(owner)
    })
}

/** Detach this agent from a project another agent keeps (the safe half of deleting a shared project). */
export function removePortalProjectAgentSynced(
  owner: AgentSidebarOwner,
  project: Pick<PortalProject, 'agents' | 'backend' | 'id'>
): boolean {
  const ownerProfile = owner.profile.trim().toLowerCase()
  const remaining = (project.agents ?? []).filter(agent => agent.trim().toLowerCase() !== ownerProfile)

  if (remaining.length === 0) {
    return false
  }

  setPortalProjectAgentsSynced(owner, project, remaining)

  return true
}

export function addPortalProjectFolderSynced(
  owner: AgentSidebarOwner,
  project: Pick<PortalProject, 'agents' | 'backend' | 'folders' | 'id' | 'path'>,
  folderPath: string
): void {
  const trimmed = folderPath.trim()

  if (!trimmed) {
    return
  }

  const existing = project.folders?.length ? [...project.folders] : project.path ? [project.path] : []

  if (!existing.includes(trimmed)) {
    existing.push(trimmed)
  }

  const nextPath = project.path || trimmed
  patchPortalProject(owner, project.id, { folders: existing, path: nextPath })

  if (!project.backend) {
    return
  }

  const sharedAgents = project.agents ?? []

  void requestGatewayForAgent(
    owner.connectionId,
    owner.profile,
    'projects.add_folder',
    { id: project.id, is_primary: !project.path, path: trimmed, profile: owner.profile },
    SYNC_TIMEOUT_MS,
    undefined,
    { spawnPriority: 'foreground' }
  )
    .then(() => {
      refreshActiveProjectStores(owner)

      if (sharedAgents.length > 1) {
        refreshSharedProjectAgents(owner, sharedAgents)
      }
    })
    .catch(err => {
      notifyError(err, 'Could not attach folder', { durationMs: 0 })
      void syncPortalAgentProjects(owner)
    })
}

/** Move a session to a portal project (or detach back to loose chats when `project` is null).
 *  On `project_id`-capable backends, persists metadata-only `project_membership` via
 *  `PATCH /api/sessions/{id}` without moving workspace `cwd`. On older backends lacking `project_id`,
 *  falls back to local state + legacy `session.workspace.move` for folder-backed projects.
 *  Resolves to `true` when the move succeeded and `false` when a backend write failed. */
export async function moveSessionToPortalProjectSynced(
  owner: AgentSidebarOwner,
  sessionId: string,
  project: Pick<PortalProject, 'backend' | 'id' | 'path'> | null,
  options?: { detach?: boolean; resetToAuto?: boolean }
): Promise<boolean> {
  if (project && !project.backend) {
    return moveSessionToLocalPortalProject(
      owner,
      sessionId,
      project,
      ownerSupportsProjectMembership(owner, ownerLoadedSessions(owner))
    )
  }

  if (ownerSupportsProjectMembership(owner, ownerLoadedSessions(owner))) {
    const membership: ProjectMembershipEdit = options?.resetToAuto
      ? { state: 'auto' }
      : project
        ? { project_id: project.id, state: 'assigned' }
        : options?.detach
          ? { state: 'detached' }
          : { state: 'auto' }

    return persistPortalSessionMembership(owner, sessionId, membership)
  }

  moveSessionToPortalProject(owner, sessionId, project?.id ?? null, options)

  if (project === null && options?.detach) {
    const loaded = ownerLoadedSessions(owner).some(row => sessionMatchesStoredId(row, sessionId))

    if (!loaded) {
      const hydrated = portalSessionRowFor([], $portalProjectSessions.get(), owner, sessionId)

      if (hydrated) {
        hydrateCarriedPortalSession(owner, sessionId, hydrated, captureSessionTombstoneGenerations())
      }
    }
  }

  if (project?.backend && project.path) {
    try {
      await moveWorkspaceSession(owner, sessionId, project.path)
      void syncPortalAgentProjects(owner)
    } catch (err) {
      notifyError(err, 'Could not move chat folder')

      return false
    }
  }

  return true
}

/** File a chat in a local-only (`localStorage`) project. The resolver honours that filing only while
 *  the backend membership is `auto` (NULL), so on a capable backend an assigned or detached chat is
 *  reset to `auto` first; without it the move would report success and change nothing. */
async function moveSessionToLocalPortalProject(
  owner: AgentSidebarOwner,
  sessionId: string,
  project: Pick<PortalProject, 'id'>,
  backendCapable: boolean,
  identity?: MembershipWriteIdentity
): Promise<boolean> {
  if (backendCapable) {
    return persistPortalSessionMembership(owner, sessionId, { state: 'auto' }, project.id, identity)
  }

  moveSessionToPortalProject(owner, sessionId, project.id)

  return true
}

export interface PortalMembershipUndoTarget {
  backendSupported: boolean
  storedProjectId: string | null | undefined
  fallbackProject: Pick<PortalProject, 'backend' | 'id' | 'path'> | null
  /** Where the move being undone left the chat: its stored `project_id` and, for a local-only
   *  project, its local filing. Undo restores only while the chat is still there. */
  movedTo?: { localProjectId?: string; storedProjectId: string | null }
}

/** Whether a move of this window newer than the chat's newest landed one is still in flight: the
 *  stored membership and local filing an Undo fence reads do not show it yet. An older write still
 *  in flight cannot repaint the landed move (its reply is ordered by revision), so it does not count.
 *  Without a landed revision to order by, any write in flight counts. */
function membershipWritePending(owner: AgentSidebarOwner, sessionId: string): boolean {
  const writes = membershipWrites.get(portalOptimisticKey(owner, sessionId))

  if (!writes?.pending.size) {
    return false
  }

  const landed = writes.applied?.generation

  return landed === undefined || [...writes.pending].some(generation => generation > landed)
}

/** The fence an Undo write is sent on, read when Undo runs: `null` when the chat has moved on since
 *  the move being undone, a newer move of this window is still in flight, or its stored membership
 *  can't be read, so the restore must not be sent; `undefined` when there is nothing to check. */
async function undoFence(
  owner: AgentSidebarOwner,
  sessionId: string,
  movedTo: PortalMembershipUndoTarget['movedTo']
): Promise<MembershipWriteIdentity | null | undefined> {
  if (!movedTo) {
    return undefined
  }

  if (membershipWritePending(owner, sessionId)) {
    return null
  }

  let snapshot

  try {
    snapshot = await getSessionMutationSnapshot(sessionId, scopeForPortalOwner(owner))
  } catch {
    return null
  }

  // A move started while the snapshot was read is not in it either.
  if (membershipWritePending(owner, sessionId)) {
    return null
  }

  if (!snapshot || !Object.hasOwn(snapshot, 'project_id')) {
    return undefined
  }

  const localMoved =
    movedTo.localProjectId !== undefined && portalLocalFilingFor(owner, sessionId) !== movedTo.localProjectId

  if (!snapshot.exists || (snapshot.project_id ?? null) !== movedTo.storedProjectId || localMoved) {
    return null
  }

  return {
    expected_revision: snapshot.runtime_revision,
    ...(typeof snapshot.runtime_generation === 'number' ? { expected_generation: snapshot.runtime_generation } : {}),
    request_id: randomUuid()
  }
}

/** Exact Undo restore: on capable backends, restores the exact prior `sessions.project_id` tri-state
 *  (`assigned`, `detached`, or `auto` / `NULL`); on older backends, uses the legacy local/cwd Undo.
 *  A chat moved again after the move being undone (here or on another device) stays where it is. */
export async function restorePortalSessionMembershipSynced(
  owner: AgentSidebarOwner,
  sessionId: string,
  prior: PortalMembershipUndoTarget
): Promise<boolean> {
  if (prior.backendSupported || ownerSupportsProjectMembership(owner, ownerLoadedSessions(owner))) {
    const identity = await undoFence(owner, sessionId, prior.movedTo)

    if (identity === null) {
      return false
    }

    // A chat filed in a local-only project had an `auto` backend membership plus its local filing.
    if ((prior.storedProjectId ?? null) === null && prior.fallbackProject && !prior.fallbackProject.backend) {
      return moveSessionToLocalPortalProject(owner, sessionId, prior.fallbackProject, true, identity)
    }

    const membership: ProjectMembershipEdit =
      prior.storedProjectId === DETACHED_PORTAL_PROJECT
        ? { state: 'detached' }
        : typeof prior.storedProjectId === 'string' && prior.storedProjectId
          ? { project_id: prior.storedProjectId, state: 'assigned' }
          : { state: 'auto' }

    return persistPortalSessionMembership(owner, sessionId, membership, undefined, identity)
  }

  return moveSessionToPortalProjectSynced(owner, sessionId, prior.fallbackProject, {
    detach: prior.fallbackProject === null
  })
}

const DETACHED_RETRY_DELAYS_MS = [2_000, 8_000, 30_000]
const detachedInFlight = new Map<string, Promise<void>>()
const pendingDetachedRecheck = new Set<string>()
const detachedSettled = new Map<string, { epoch: string; ids: Set<string> }>()
const detachedTransientFailures = new Map<string, { failures: number; retryAt: number }>()
const detachedRetryTimers = new Map<string, { at: number; timer: ReturnType<typeof setTimeout> }>()

const detachedFailureKey = (ownerKey: string, sessionId: string) => `${ownerKey}\0${sessionId}`

function callGetSessionSafe(id: string, scope: ReturnType<typeof scopeForPortalOwner>): Promise<SessionInfo> {
  try {
    return Promise.resolve(getSession(id, scope))
  } catch (error) {
    return Promise.reject(error)
  }
}

function isDetachedGoneLookup(error: unknown): boolean {
  const message = error instanceof Error ? error.message : String(error ?? '')

  return /\b(404|410)\b|session not found/i.test(message)
}

function detachedOwnerRow(session: SessionInfo, owner: AgentSidebarOwner): SessionInfo {
  const connectionId = session.connection_id?.trim() || owner.connectionId || undefined

  return {
    ...session,
    profile: session.profile?.trim() || owner.profile || 'default',
    ...(connectionId ? { connection_id: connectionId } : {})
  }
}

function scheduleDetachedRetry(owner: AgentSidebarOwner, ownerKey: string): void {
  const prefix = detachedFailureKey(ownerKey, '')
  const now = Date.now()
  let next = Number.POSITIVE_INFINITY

  for (const [failureKey, { retryAt }] of detachedTransientFailures) {
    if (failureKey.startsWith(prefix) && retryAt > now) {
      next = Math.min(next, retryAt)
    }
  }

  const pending = detachedRetryTimers.get(ownerKey)

  if (next === Number.POSITIVE_INFINITY || (pending && pending.at <= next)) {
    return
  }

  if (pending) {
    clearTimeout(pending.timer)
  }

  const timer = setTimeout(() => {
    detachedRetryTimers.delete(ownerKey)
    void (detachedInFlight.get(ownerKey) ?? Promise.resolve()).then(() => fetchDetachedPortalSessions(owner))
  }, next - now)

  detachedRetryTimers.set(ownerKey, { at: next, timer })
}

function settledDetachedIdsFor(ownerKey: string, epoch: string): Set<string> {
  const entry = detachedSettled.get(ownerKey)

  if (entry && entry.epoch === epoch) {
    return entry.ids
  }

  const ids = new Set<string>()
  detachedSettled.set(ownerKey, { epoch, ids })

  return ids
}

function detachedCandidatesFor(owner: AgentSidebarOwner, loaded: readonly SessionInfo[]): string[] {
  const persisted = persistedPortalDetachedIdsFor($portalDetachedSessionIds.get(), owner)
  const legacy = ownerSupportsProjectMembership(owner, loaded)
    ? []
    : localFiledSessionIdsForProject(
        agentPortalProjectsFor($portalAgentProjects.get(), owner).sessionProject,
        DETACHED_PORTAL_PROJECT
      )

  return [...new Set([...persisted, ...legacy])]
}

function applyDetachedLookupResult(params: {
  detachedId: string
  fetchMembershipEpoch: number
  forgetIds: string[]
  owner: AgentSidebarOwner
  ownerKey: string
  result: PromiseSettledResult<SessionInfo>
  settled: Set<string>
  tombstones: ReturnType<typeof captureSessionTombstoneGenerations>
}): void {
  const { detachedId, fetchMembershipEpoch, forgetIds, owner, ownerKey, result, settled, tombstones } = params
  const failureKey = detachedFailureKey(ownerKey, detachedId)

  if (result.status === 'fulfilled' && result.value?.id) {
    const hasBackendProjectId = Object.hasOwn(result.value, 'project_id')
    const [row] = keepLandedPortalMemberships([detachedOwnerRow(result.value, owner)], fetchMembershipEpoch)
    const removed = row.archived || row.hidden || tombstoneRowIds(row).some(id => sessionRemovalIntersected(tombstones, id))

    if (removed) {
      forgetIds.push(detachedId)
    } else if (hasBackendProjectId) {
      if (row.project_id === DETACHED_PORTAL_PROJECT) {
        hydrateCarriedPortalSession(owner, detachedId, row, tombstones)
      } else {
        forgetIds.push(detachedId)
      }
    } else if (
      agentPortalProjectsFor($portalAgentProjects.get(), owner).sessionProject[detachedId] === DETACHED_PORTAL_PROJECT
    ) {
      hydrateCarriedPortalSession(owner, detachedId, row, tombstones)
    } else {
      forgetIds.push(detachedId)
    }
  } else if (result.status === 'rejected' && !isDetachedGoneLookup(result.reason)) {
    if (isGatewayReauthRequired(result.reason)) {
      return
    }

    const failures = (detachedTransientFailures.get(failureKey)?.failures ?? 0) + 1

    if (failures <= DETACHED_RETRY_DELAYS_MS.length) {
      detachedTransientFailures.set(failureKey, {
        failures,
        retryAt: Date.now() + DETACHED_RETRY_DELAYS_MS[failures - 1]
      })

      return
    }
  } else {
    forgetIds.push(detachedId)
  }

  detachedTransientFailures.delete(failureKey)
  settled.add(detachedId)
}

/** Revalidate persisted older detached chats that fell outside both `$sessions` and `projects.tree`'s
 *  `__no_project__` preview window (or legacy `sessionProject[id] === ""` detaches) via `getSession`.
 *  Confirmed deletions, archives, and backend re-filings drop cleanly without resurrecting stale rows. */
export function fetchDetachedPortalSessions(owner: AgentSidebarOwner): Promise<void> {
  if (!isPortalOwnerRegistered(owner)) {
    return Promise.resolve()
  }

  const ownerKey = agentSidebarKey(owner)
  const existing = detachedInFlight.get(ownerKey)

  if (existing) {
    pendingDetachedRecheck.add(ownerKey)

    return existing.then(() => {
      if (pendingDetachedRecheck.delete(ownerKey)) {
        return fetchDetachedPortalSessions(owner)
      }
    })
  }

  const syncEpoch = capturePortalSyncEpoch(owner)
  const epochKey = `${syncEpoch.connectionEpoch}:${syncEpoch.ownerEpoch}`
  const settled = settledDetachedIdsFor(ownerKey, epochKey)
  const loaded = $sessions.get().filter(row => sessionRowMatchesPortalOwner(row, owner))
  const knownRows = [
    ...loaded,
    ...($portalNoProjectPreviewSessions.get()[ownerKey] ?? []),
    ...($portalNonExplicitShelfSessions.get()[ownerKey] ?? []),
    ...visiblePortalCarriedRows($portalCarriedSessions.get()).filter(row => sessionRowMatchesPortalOwner(row, owner))
  ]
  const removedNow = $removedSessionIds.get()
  const now = Date.now()

  const missing = detachedCandidatesFor(owner, loaded)
    .filter(
      id =>
        !settled.has(id) &&
        !removedNow.has(id) &&
        (detachedTransientFailures.get(detachedFailureKey(ownerKey, id))?.retryAt ?? 0) <= now &&
        !knownRows.some(row => sessionMatchesStoredId(row, id))
    )
    .slice(0, MAX_PERSISTED_DETACHED_PER_OWNER)

  if (missing.length === 0) {
    scheduleDetachedRetry(owner, ownerKey)

    return Promise.resolve()
  }

  const tombstones = captureSessionTombstoneGenerations()
  const fetchMembershipEpoch = captureMembershipWriteEpoch()

  const job = Promise.allSettled(missing.map(id => callGetSessionSafe(id, scopeForPortalOwner(owner))))
    .then(results => {
      if (!isPortalSyncCurrent(owner, syncEpoch)) {
        return
      }

      const activeSettled = settledDetachedIdsFor(ownerKey, epochKey)
      const forgetIds: string[] = []

      results.forEach((result, index) => {
        applyDetachedLookupResult({
          detachedId: missing[index],
          fetchMembershipEpoch,
          forgetIds,
          owner,
          ownerKey,
          result,
          settled: activeSettled,
          tombstones
        })
      })

      if (forgetIds.length > 0) {
        forgetPortalDetachedSessions(owner, forgetIds)
      }

      scheduleDetachedRetry(owner, ownerKey)
    })
    .finally(() => {
      detachedInFlight.delete(ownerKey)
    })

  detachedInFlight.set(ownerKey, job)

  return job
}

/** Clear in-memory detached-lookup settlement and retries (test helper). */
export function resetDetachedPortalSessionHydration(): void {
  for (const { timer } of detachedRetryTimers.values()) {
    clearTimeout(timer)
  }

  detachedRetryTimers.clear()
  detachedTransientFailures.clear()
  detachedSettled.clear()
  detachedInFlight.clear()
  pendingDetachedRecheck.clear()
}
