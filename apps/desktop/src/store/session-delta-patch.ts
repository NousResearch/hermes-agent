import { getSession, type ProfileScope, type SessionInfo } from '@/hermes'
import { sameCronSignature } from '@/lib/session-signatures'
import { filedSource, isMessagingSource, normalizeSessionSource } from '@/lib/session-source'
import { syncArchivedOwnerRow } from '@/store/archived-owner-rows'
import {
  changeNoticeConnectionMatches,
  changeNoticeOwnerKey,
  normalizeChangeConnectionId,
  normalizeChangeProfile
} from '@/store/change-notice-keys'
import { dropClosedChat } from '@/store/closed-tabs'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import {
  beginDeltaFenceRead,
  endDeltaFenceRead,
  isDeltaTargetCurrent
} from '@/store/delta-refresh-watermarks'
import {
  $gatewayBootGeneration,
  type MergedOwnerSessionsDelta,
  type MergedSessionsChangeBatch
} from '@/store/live-sync'
import { patchPortalProjectSessionRow, removePortalProjectSessionRow } from '@/store/portal-project-delta'
import { captureMembershipWriteEpoch, keepLandedPortalMemberships } from '@/store/portal-projects-sync'
import { ALL_PROFILES } from '@/store/profile'
import { patchProjectTreeSessionRow, removeProjectTreeSessionRow } from '@/store/project-tree-delta'
import { chatListedAgain, forgetRemovedChat } from '@/store/removed-chat-copies'
import {
  $cronSessions,
  $messagingSessions,
  $sessions,
  sessionMatchesStoredId,
  setCronSessions,
  setMessagingSessions,
  setSessions
} from '@/store/session'
import { primaryConnectionId } from '@/store/session-copy'
import {
  $removedSessionIds,
  captureSessionTombstoneGenerations,
  tombstoneLifecycleChanged,
  tombstoneRowIds
} from '@/store/session-removal'
import { $workingSessionIds, getRecentlySettledSessionIds } from '@/store/session-states'
import { $sessionListSpansProfiles } from '@/store/shell-policy'
import { $archivedSessions } from '@/store/sidebar-archive'

// Sources excluded from flat Recents; `acp` remains eligible in backend project
// trees (`tui_gateway/methods_projects.py:_PROJECT_TREE_EXCLUDED_SOURCES`), while
// worker/one-shot/internal sources are excluded from both Recents and projects.
const NON_SIDEBAR_LOCAL_SOURCES = new Set(['acp', 'kanban', 'oneshot', 'subagent', 'tool'])
const NON_PROJECT_LOCAL_SOURCES = new Set(['kanban', 'oneshot', 'subagent', 'tool'])

/** Whether the project lists hold this row. A chat started here keeps its project after a messaging app
 *  took it over (#173114). */
function belongsInProjects(row: SessionInfo, source: null | string): boolean {
  return source !== 'cron' && !isMessagingSource(filedSource(row)) && !(source && NON_PROJECT_LOCAL_SOURCES.has(source))
}

const MAX_DELTA_FENCE_KEYS = 2048
const deltaWriteEpochBySession = new Map<string, number>()

function deltaFenceKey(owner: { connectionId: null | string; profile: string }, sessionId: string): string {
  return `${changeNoticeOwnerKey(owner.connectionId, owner.profile)}\u0000${sessionId}`
}

function advanceDeltaWriteFence(owner: { connectionId: null | string; profile: string }, sessionId: string): number {
  const key = deltaFenceKey(owner, sessionId)
  const next = (deltaWriteEpochBySession.get(key) ?? 0) + 1
  deltaWriteEpochBySession.delete(key)
  deltaWriteEpochBySession.set(key, next)

  if (deltaWriteEpochBySession.size > MAX_DELTA_FENCE_KEYS) {
    const oldest = deltaWriteEpochBySession.keys().next().value

    if (oldest !== undefined) {
      deltaWriteEpochBySession.delete(oldest)
    }
  }

  return next
}

interface DeltaWriteStamp {
  bootGeneration: number
  startedAt: number
  writeEpoch: number
}

function isCoreDeltaWriteCurrent(
  owner: { connectionId: null | string; profile: string },
  sessionId: string,
  stamp: DeltaWriteStamp
): boolean {
  return (
    $gatewayBootGeneration.get() === stamp.bootGeneration &&
    deltaWriteEpochBySession.get(deltaFenceKey(owner, sessionId)) === stamp.writeEpoch
  )
}

interface AllowedDeltaTargets {
  archived: boolean
  cron: boolean
  isPortalProjectCurrent: (projectId: string) => boolean
  messaging: boolean
  projectTree: boolean
  /** When the answer was asked for; none for a notice that needs no read. */
  readAt?: number
  recents: boolean
}

const ALL_DELTA_TARGETS: AllowedDeltaTargets = {
  archived: true,
  cron: true,
  isPortalProjectCurrent: () => true,
  messaging: true,
  projectTree: true,
  recents: true
}

function allowedTargetsFor(
  owner: { connectionId: null | string; profile: string },
  stamp: DeltaWriteStamp,
  sessionId: string
): AllowedDeltaTargets {
  return {
    archived: isDeltaTargetCurrent('archived', owner, stamp.startedAt, { sessionId }),
    cron: isDeltaTargetCurrent('cron', owner, stamp.startedAt, { sessionId }),
    isPortalProjectCurrent: projectId =>
      isDeltaTargetCurrent('portalProjects', owner, stamp.startedAt, { projectId, sessionId }),
    messaging: isDeltaTargetCurrent('messaging', owner, stamp.startedAt, { sessionId }),
    projectTree: isDeltaTargetCurrent('projectTree', owner, stamp.startedAt, { sessionId }),
    readAt: stamp.startedAt,
    recents: isDeltaTargetCurrent('recents', owner, stamp.startedAt, { sessionId })
  }
}

function rowMatchesOwner(
  row: Pick<SessionInfo, 'connection_id' | 'profile'>,
  owner: { connectionId: null | string; profile: string }
): boolean {
  return (
    normalizeChangeProfile(row.profile) === normalizeChangeProfile(owner.profile) &&
    changeNoticeConnectionMatches(row.connection_id ?? null, owner.connectionId)
  )
}

function isNotFoundError(err: unknown): boolean {
  const status = (err as { status?: number } | null | undefined)?.status

  if (status === 404) {
    return true
  }

  const msg = err instanceof Error ? err.message : String(err ?? '')

  return /\b404\b|not found/i.test(msg)
}

function removeFromSlice(
  setter: (updater: (prev: SessionInfo[]) => SessionInfo[]) => void,
  owner: { connectionId: null | string; profile: string },
  sessionId: string
): void {
  setter(prev => {
    const kept = prev.filter(row => !(sessionMatchesStoredId(row, sessionId) && rowMatchesOwner(row, owner)))

    return kept.length === prev.length ? prev : kept
  })
}

function removeFromArchivedSlice(owner: { connectionId: null | string; profile: string }, sessionId: string): boolean {
  const prev = $archivedSessions.get()
  const kept = prev.filter(row => !(sessionMatchesStoredId(row, sessionId) && rowMatchesOwner(row, owner)))

  if (kept.length === prev.length) {
    return false
  }

  $archivedSessions.set(kept)

  return true
}

/** Log a removal the gateway confirmed, only for the lists this answer is still recent enough to change. */
function logConfirmedRemoval(
  owner: { connectionId: null | string; profile: string },
  sessionIds: string[],
  allow: AllowedDeltaTargets
): void {
  const lists = (['cron', 'messaging', 'recents'] as const).filter(list => allow[list])
  forgetRemovedChat({ connection_id: noticeMachine(owner), profile: owner.profile }, sessionIds, { at: allow.readAt, lists })
}

/** A notice that names no machine is this computer's, unless the window is on a remote without a name. */
const noticeMachine = (owner: { connectionId: null | string }) =>
  owner.connectionId ?? (primaryConnectionId() ? 'local' : null)

/** An archived or hidden chat left the lists for good; an empty one or one hidden here only optimistically did not. */
function logRemovedRow(
  owner: { connectionId: null | string; profile: string },
  row: SessionInfo,
  hidden: boolean,
  allow: AllowedDeltaTargets
): void {
  if (row.archived || hidden) {
    logConfirmedRemoval(owner, tombstoneRowIds(row), allow)
  }
}

function removeSessionEverywhere(
  owner: { connectionId: null | string; profile: string },
  sessionId: string,
  includeArchived = false,
  allow: AllowedDeltaTargets = ALL_DELTA_TARGETS
): { needsProjectTreeRefresh: boolean; removedArchived: boolean } {
  if (allow.recents) {
    removeFromSlice(setSessions, owner, sessionId)
  }

  if (allow.cron) {
    removeFromSlice(setCronSessions, owner, sessionId)
  }

  if (allow.messaging) {
    removeFromSlice(setMessagingSessions, owner, sessionId)
  }

  const needsProjectTreeRefresh = allow.projectTree ? removeProjectTreeSessionRow(owner, sessionId).ambiguous : false

  removePortalProjectSessionRow(owner, sessionId, allow.isPortalProjectCurrent)

  const removedArchived = includeArchived && allow.archived ? removeFromArchivedSlice(owner, sessionId) : false

  return { needsProjectTreeRefresh, removedArchived }
}

function recencyOf(row: SessionInfo): number {
  return Number(row.last_active || row.started_at || 0)
}

function samePatchedSlice(prev: SessionInfo[], next: SessionInfo[]): boolean {
  if (!sameCronSignature(prev, next)) {
    return false
  }

  for (let idx = 0; idx < prev.length; idx += 1) {
    const a = prev[idx]
    const b = next[idx]

    if (
      Boolean(a.unread) !== Boolean(b.unread) ||
      Boolean(a.is_active) !== Boolean(b.is_active) ||
      Boolean(a.is_running) !== Boolean(b.is_running)
    ) {
      return false
    }
  }

  return true
}

function upsertInSlice(
  setter: (updater: (prev: SessionInfo[]) => SessionInfo[]) => void,
  owner: { connectionId: null | string; profile: string },
  patched: SessionInfo
): void {
  setter(prev => {
    const index = prev.findIndex(row => sessionMatchesStoredId(row, patched.id) && rowMatchesOwner(row, owner))
    const next =
      index >= 0
        ? prev.map((row, idx) => (idx === index ? patched : row))
        : [patched, ...prev]

    next.sort((a, b) => recencyOf(b) - recencyOf(a))

    return samePatchedSlice(prev, next) ? prev : next
  })
}

function findExistingRow(
  owner: { connectionId: null | string; profile: string },
  sessionId: string
): SessionInfo | undefined {
  for (const slice of [$sessions.get(), $messagingSessions.get(), $cronSessions.get()]) {
    const found = slice.find(row => sessionMatchesStoredId(row, sessionId) && rowMatchesOwner(row, owner))

    if (found) {
      return found
    }
  }

  return undefined
}

function derivePatchedUnread(
  fetched: SessionInfo,
  existing: SessionInfo | undefined,
  fallbackLastActive: number
): boolean | undefined {
  if (fetched.unread !== undefined) {
    return Boolean(fetched.unread)
  }

  if (fetched.last_read_at === null) {
    return false
  }

  if (typeof fetched.last_read_at === 'number') {
    if (fallbackLastActive > fetched.last_read_at) {
      return true
    }

    if (existing && (fetched.message_count ?? 0) > (existing.message_count ?? 0)) {
      return true
    }

    return false
  }

  return existing?.unread
}

function resolvePatchedLastActive(
  fetched: SessionInfo & { last_activity_at?: number },
  existing: SessionInfo | undefined
): number {
  // Mirror the backend's last_active contract (latest activity or message, else
  // started_at). ended_at is a close stamp, not activity: background closes
  // (orphan reap, idle timeout) set it to "now" on long-idle sessions.
  return Math.max(
    Number(existing?.last_active || 0),
    Number(fetched.last_active || 0),
    Number(fetched.last_activity_at || 0),
    Number(fetched.started_at || 0)
  )
}

function resolvePatchedConnectionId(
  fetched: SessionInfo,
  owner: { connectionId: null | string; profile: string },
  activeConnectionId: null | string
): null | string {
  if (fetched.connection_id) {
    return null
  }

  if (owner.connectionId) {
    return owner.connectionId
  }

  return activeConnectionId && activeConnectionId !== 'local' ? 'local' : null
}

function normalizePatchedRow(
  fetched: SessionInfo,
  existing: SessionInfo | undefined,
  owner: { connectionId: null | string; profile: string },
  activeConnectionId: null | string
): SessionInfo {
  const raw = fetched as SessionInfo & {
    hidden?: boolean | number
    last_activity_at?: number
    last_read_at?: null | number
  }
  const profile = normalizeChangeProfile(fetched.profile || owner.profile)
  const fallbackLastActive = resolvePatchedLastActive(raw, existing)
  const isActive =
    fetched.is_active !== undefined
      ? Boolean(fetched.is_active)
      : fetched.ended_at == null && Date.now() / 1000 - fallbackLastActive < 300
  const isRunning =
    fetched.is_running !== undefined
      ? Boolean(fetched.is_running)
      : fetched.ended_at != null && existing?.is_running
        ? false
        : undefined
  const unread = derivePatchedUnread(raw, existing, fallbackLastActive)
  const stampedConnectionId = resolvePatchedConnectionId(fetched, owner, activeConnectionId)

  return {
    ...(existing ?? {}),
    ...fetched,
    ...(stampedConnectionId ? { connection_id: stampedConnectionId } : {}),
    archived: Boolean(fetched.archived),
    is_active: isActive,
    is_default_profile: profile === 'default',
    ...(isRunning !== undefined ? { is_running: isRunning } : {}),
    last_active: fallbackLastActive,
    pinned: Boolean(fetched.pinned),
    preview: fetched.preview || existing?.preview || null,
    profile,
    ...(unread !== undefined ? { unread } : {}),
    ...(existing?._lineage_root_id && !fetched._lineage_root_id
      ? { _lineage_root_id: existing._lineage_root_id }
      : {}),
    ...(existing?._lineage_ids && !fetched._lineage_ids ? { _lineage_ids: existing._lineage_ids } : {})
  }
}

export interface StalePortalProjectTarget {
  connectionId: null | string
  profile: string
  projectId: string
}

export interface SessionDeltaPatchResult {
  fallbackToFullRefresh: boolean
  needsProjectTreeRefresh: boolean
  stalePortalProjects: StalePortalProjectTarget[]
  touchedArchived: boolean
}

function rowIsTombstoned(row: SessionInfo): boolean {
  const tombstones = $removedSessionIds.get()

  return tombstones.size > 0 && tombstoneRowIds(row).some(id => tombstones.has(id))
}

function fetchScopeFor(
  owner: { connectionId: null | string; profile: string },
  activeConnectionId: null | string
): ProfileScope {
  // Always forward an explicit 'local' pin when a registry connection is active
  // so a remote primary never absorbs reads for a local secondary notice.
  const connectionId = owner.connectionId ?? (activeConnectionId ? 'local' : undefined)

  return {
    ...(connectionId ? { connectionId } : {}),
    profile: owner.profile
  }
}

/** The listing's message floor: a row needs a message, unless it is a voice-only chat (`_voice_chat`). */
const belowMessageFloor = (row: SessionInfo) => (row.message_count ?? 0) < 1 && row._voice_chat !== true

/** Its turn is running or just ended, so a row with no message is a first send read before the gateway
 *  stored it, not an empty draft. A list refresh keeps the same rows (`sessionsToKeep`). */
const hasLiveTurn = (id: string) => $workingSessionIds.get().includes(id) || getRecentlySettledSessionIds().includes(id)

function shouldRemoveFromSidebar(row: SessionInfo, hidden: boolean): boolean {
  return Boolean(
    row.archived ||
    hidden ||
    row.is_internal_child ||
    rowIsTombstoned(row) ||
    (belowMessageFloor(row) && !hasLiveTurn(row.id))
  )
}

function reconcileArchivedForDelta(
  owner: { connectionId: null | string; profile: string },
  row: SessionInfo,
  allowArchived: boolean
): boolean {
  if (!allowArchived) {
    return false
  }

  if (row.archived) {
    return true
  }

  return removeFromArchivedSlice(owner, row.id)
}

function removeFromNonTargetSlices(
  owner: { connectionId: null | string; profile: string },
  sessionId: string,
  destination: 'cron' | 'messaging' | 'recents',
  allow: AllowedDeltaTargets,
  keepInProjects: boolean
): boolean {
  let needsProjectTreeRefresh = false

  if (destination !== 'recents') {
    if (allow.recents) {
      removeFromSlice(setSessions, owner, sessionId)
    }

    if (allow.projectTree && !keepInProjects) {
      needsProjectTreeRefresh = removeProjectTreeSessionRow(owner, sessionId).ambiguous
    }

    if (!keepInProjects) {
      removePortalProjectSessionRow(owner, sessionId, allow.isPortalProjectCurrent)
    }
  }

  if (destination !== 'cron' && allow.cron) {
    removeFromSlice(setCronSessions, owner, sessionId)
  }

  if (destination !== 'messaging' && allow.messaging) {
    removeFromSlice(setMessagingSessions, owner, sessionId)
  }

  return needsProjectTreeRefresh
}

function patchProjectCaches(
  owner: { connectionId: null | string; profile: string },
  row: SessionInfo,
  allow: AllowedDeltaTargets,
  activeConnectionId: null | string
): { needsProjectTreeRefresh: boolean; stalePortalProjects: StalePortalProjectTarget[] } {
  const portal = patchPortalProjectSessionRow(owner, row, allow.isPortalProjectCurrent)
  // Match `fetchScopeFor`: pin local secondary refreshes explicitly to `'local'`
  // when a registry connection is active so a remote primary never serves them.
  const routedConnectionId = owner.connectionId ?? (activeConnectionId ? 'local' : null)
  const stalePortalProjects = portal.staleProjectIds.map(projectId => ({
    connectionId: routedConnectionId,
    profile: owner.profile,
    projectId
  }))
  const needsProjectTreeRefresh = allow.projectTree
    ? patchProjectTreeSessionRow(owner, row).needsProjectTreeRefresh
    : false

  return { needsProjectTreeRefresh, stalePortalProjects }
}

function routeNonSidebarLocalSource(
  owner: { connectionId: null | string; profile: string },
  row: SessionInfo,
  source: string,
  allow: AllowedDeltaTargets,
  activeConnectionId: null | string
): { needsProjectTreeRefresh: boolean; stalePortalProjects: StalePortalProjectTarget[] } {
  if (NON_PROJECT_LOCAL_SOURCES.has(source)) {
    return {
      needsProjectTreeRefresh: removeSessionEverywhere(owner, row.id, false, allow).needsProjectTreeRefresh,
      stalePortalProjects: []
    }
  }

  // Top-level ACP chats stay excluded from flat Recents/Cron/Messaging lists
  // while remaining eligible inside backend project trees and Portal projects.
  if (allow.recents) {
    removeFromSlice(setSessions, owner, row.id)
  }

  if (allow.cron) {
    removeFromSlice(setCronSessions, owner, row.id)
  }

  if (allow.messaging) {
    removeFromSlice(setMessagingSessions, owner, row.id)
  }

  return patchProjectCaches(owner, row, allow, activeConnectionId)
}

function upsertInDestinationSlice(
  owner: { connectionId: null | string; profile: string },
  row: SessionInfo,
  destination: 'cron' | 'messaging' | 'recents',
  allow: AllowedDeltaTargets,
  activeConnectionId: null | string,
  skipProjectCaches = false
): { needsProjectTreeRefresh: boolean; stalePortalProjects: StalePortalProjectTarget[] } {
  if (allow[destination]) {
    chatListedAgain({ ...row, connection_id: row.connection_id ?? noticeMachine(owner) ?? undefined }, allow.readAt)
  }

  if (destination === 'cron') {
    if (allow.cron) {
      upsertInSlice(setCronSessions, owner, row)
    }

    return { needsProjectTreeRefresh: false, stalePortalProjects: [] }
  }

  if (destination === 'messaging') {
    if (allow.messaging) {
      upsertInSlice(setMessagingSessions, owner, row)
    }
  } else if (allow.recents) {
    upsertInSlice(setSessions, owner, row)
  }

  if (skipProjectCaches) {
    return { needsProjectTreeRefresh: false, stalePortalProjects: [] }
  }

  return patchProjectCaches(owner, row, allow, activeConnectionId)
}

function routePatchedSessionRow(
  owner: { connectionId: null | string; profile: string },
  row: SessionInfo,
  existing: SessionInfo | undefined,
  hidden: boolean,
  allow: AllowedDeltaTargets,
  activeConnectionId: null | string,
  subagentVisibleInSidebar = false
): SessionDeltaPatchResult {
  const touchedArchived = reconcileArchivedForDelta(owner, row, allow.archived)
  syncArchivedOwnerRow(row)

  if (shouldRemoveFromSidebar(row, hidden)) {
    logRemovedRow(owner, row, hidden, allow)

    const { needsProjectTreeRefresh } = removeSessionEverywhere(owner, row.id, !row.archived, allow)

    return { fallbackToFullRefresh: false, needsProjectTreeRefresh, stalePortalProjects: [], touchedArchived }
  }

  if (belowMessageFloor(row)) {
    return emptyDeltaPatchResult({ touchedArchived })
  }

  const source = normalizeSessionSource(row.source ?? '')

  if (source && NON_SIDEBAR_LOCAL_SOURCES.has(source) && !subagentVisibleInSidebar) {
    const projectSync = routeNonSidebarLocalSource(owner, row, source, allow, activeConnectionId)

    return {
      fallbackToFullRefresh: false,
      needsProjectTreeRefresh: projectSync.needsProjectTreeRefresh,
      stalePortalProjects: projectSync.stalePortalProjects,
      touchedArchived
    }
  }
  const destination: 'cron' | 'messaging' | 'recents' =
    source === 'cron' ? 'cron' : isMessagingSource(source) ? 'messaging' : 'recents'

  const inProjects = belongsInProjects(row, source)
  const evictionNeedsTree = removeFromNonTargetSlices(owner, row.id, destination, allow, inProjects)

  // A brand-new or off-page untitled chat needs its first-message preview from
  // the list endpoint, unless a fresher refresh for that slice fenced this owner.
  // For Recents rows, still patch project caches (and keep their refresh targets)
  // because the flat-list fallback does not refresh `$projectTree` or Portal projects.
  const skipProjectCaches = !inProjects

  if (!existing && !row.title?.trim() && !row.preview?.trim()) {
    const destinationAllowed =
      destination === 'cron' ? allow.cron : destination === 'messaging' ? allow.messaging : allow.recents
    const projectSync =
      destination === 'recents' && !skipProjectCaches
        ? patchProjectCaches(owner, row, allow, activeConnectionId)
        : { needsProjectTreeRefresh: false, stalePortalProjects: [] }

    return {
      fallbackToFullRefresh: destinationAllowed,
      needsProjectTreeRefresh: evictionNeedsTree || projectSync.needsProjectTreeRefresh,
      stalePortalProjects: projectSync.stalePortalProjects,
      touchedArchived
    }
  }

  const upsertSync = upsertInDestinationSlice(
    owner,
    row,
    destination,
    allow,
    activeConnectionId,
    skipProjectCaches
  )

  return {
    fallbackToFullRefresh: false,
    needsProjectTreeRefresh: evictionNeedsTree || upsertSync.needsProjectTreeRefresh,
    stalePortalProjects: upsertSync.stalePortalProjects,
    touchedArchived
  }
}

function anyListTargetAllowed(allow: AllowedDeltaTargets): boolean {
  return allow.recents || allow.cron || allow.messaging
}

function emptyDeltaPatchResult(
  overrides: Partial<SessionDeltaPatchResult> = {}
): SessionDeltaPatchResult {
  return {
    fallbackToFullRefresh: false,
    needsProjectTreeRefresh: false,
    stalePortalProjects: [],
    touchedArchived: false,
    ...overrides
  }
}

async function applySingleSessionDelta(
  owner: { connectionId: null | string; profile: string },
  sessionId: string,
  activeConnectionId: null | string,
  bootGeneration: number
): Promise<SessionDeltaPatchResult> {
  const startedAt = beginDeltaFenceRead()
  const stamp: DeltaWriteStamp = {
    bootGeneration,
    startedAt,
    writeEpoch: advanceDeltaWriteFence(owner, sessionId)
  }

  try {
    const tombstoneSnapshot = captureSessionTombstoneGenerations()
    const membershipEpoch = captureMembershipWriteEpoch()
    const existing = findExistingRow(owner, sessionId)
    let fetched: SessionInfo

    try {
      fetched = await getSession(sessionId, fetchScopeFor(owner, activeConnectionId))
    } catch (err) {
      if (!isCoreDeltaWriteCurrent(owner, sessionId, stamp)) {
        return emptyDeltaPatchResult()
      }

      const allow = allowedTargetsFor(owner, stamp, sessionId)

      if (isNotFoundError(err)) {
        logConfirmedRemoval(owner, [sessionId], allow)
        const { needsProjectTreeRefresh, removedArchived } = removeSessionEverywhere(owner, sessionId, true, allow)

        return emptyDeltaPatchResult({ needsProjectTreeRefresh, touchedArchived: removedArchived })
      }

      return emptyDeltaPatchResult({ fallbackToFullRefresh: anyListTargetAllowed(allow) })
    }

    if (!isCoreDeltaWriteCurrent(owner, sessionId, stamp)) {
      return emptyDeltaPatchResult()
    }

    const allow = allowedTargetsFor(owner, stamp, sessionId)

    if (!fetched || typeof fetched !== 'object') {
      return emptyDeltaPatchResult({ fallbackToFullRefresh: anyListTargetAllowed(allow) })
    }

    const raw = fetched as SessionInfo & {
      end_reason?: null | string
      hidden?: boolean | number
      show_subagents?: boolean
    }
    const source = normalizeSessionSource(fetched.source ?? '')
    // Honor an explicit boolean from the backend (false wins over any leftover cached row);
    // only fall back to scanning $sessions on older backends that omit show_subagents.
    const subagentVisibleInSidebar =
      source === 'subagent' &&
      (typeof raw.show_subagents === 'boolean'
        ? raw.show_subagents
        : $sessions.get().some(entry => normalizeSessionSource(entry.source ?? '') === 'subagent' && rowMatchesOwner(entry, owner)))
    const isNonSidebarSource = Boolean(source && NON_SIDEBAR_LOCAL_SOURCES.has(source) && !subagentVisibleInSidebar)
    // compression lineage rotation — never trigger a full sidebar reload for them.
    if (
      raw.end_reason === 'compression' ||
      (fetched.parent_session_id && !existing && !isNonSidebarSource && !subagentVisibleInSidebar)
    ) {
      return emptyDeltaPatchResult({ fallbackToFullRefresh: anyListTargetAllowed(allow) })
    }

    const normalized = normalizePatchedRow(fetched, existing, owner, activeConnectionId)

    if (tombstoneLifecycleChanged(tombstoneSnapshot, [sessionId, ...tombstoneRowIds(normalized)])) {
      return emptyDeltaPatchResult()
    }

    const [row] = keepLandedPortalMemberships([normalized], membershipEpoch)

    return routePatchedSessionRow(
      owner,
      row,
      existing,
      Boolean(raw.hidden),
      allow,
      activeConnectionId,
      subagentVisibleInSidebar
    )
  } finally {
    endDeltaFenceRead(startedAt)
  }
}

/** Apply targeted in-order S5 `sessions.changed` deltas by fetching only the named chat rows
 *  via `GET /api/sessions/{id}` and patching `$sessions`, `$messagingSessions`, `$cronSessions`,
 *  `$portalProjectSessions`, and `$projectTree` in place. Falls back cleanly to a full refresh
 *  on network error, lineage compression rotation, or a brand-new untitled row lacking preview. */
export async function applySessionsChangeDelta(
  entries: readonly MergedOwnerSessionsDelta[],
  activeConnectionId: null | string
): Promise<SessionDeltaPatchResult> {
  const batchBootGeneration = $gatewayBootGeneration.get()
  let fallbackToFullRefresh = false
  let touchedArchived = false
  let needsProjectTreeRefresh = false
  const stalePortalByKey = new Map<string, StalePortalProjectTarget>()

  for (const entry of entries) {
    const owner = { connectionId: entry.connectionId, profile: entry.profile }

    for (const deletedId of entry.deletedIds) {
      if ($gatewayBootGeneration.get() !== batchBootGeneration) {
        return emptyDeltaPatchResult()
      }

      advanceDeltaWriteFence(owner, deletedId)
      logConfirmedRemoval(owner, [deletedId], ALL_DELTA_TARGETS)
      const removed = removeSessionEverywhere(owner, deletedId, true)
      dropClosedChat([deletedId], { ...owner, connectionId: owner.connectionId ?? '' })
      touchedArchived ||= removed.removedArchived
      needsProjectTreeRefresh ||= removed.needsProjectTreeRefresh
    }

    for (const sessionId of entry.sessionIds) {
      if (entry.deletedIds.has(sessionId)) {
        continue
      }

      if ($gatewayBootGeneration.get() !== batchBootGeneration) {
        return emptyDeltaPatchResult()
      }

      const single = await applySingleSessionDelta(owner, sessionId, activeConnectionId, batchBootGeneration)

      if ($gatewayBootGeneration.get() !== batchBootGeneration) {
        return emptyDeltaPatchResult()
      }

      fallbackToFullRefresh ||= single.fallbackToFullRefresh
      touchedArchived ||= single.touchedArchived
      needsProjectTreeRefresh ||= single.needsProjectTreeRefresh

      for (const target of single.stalePortalProjects) {
        const key = `${changeNoticeOwnerKey(target.connectionId, target.profile)}\u0000${target.projectId}`

        if (!stalePortalByKey.has(key)) {
          stalePortalByKey.set(key, target)
        }
      }
    }
  }

  return {
    fallbackToFullRefresh,
    needsProjectTreeRefresh,
    stalePortalProjects: [...stalePortalByKey.values()],
    touchedArchived
  }
}

/** Connections whose chat rows are currently represented in the sidebar session lists.
 *  Classic single-profile mode only lists `activeConnectionId`; Portal spans all connected
 *  registry connections and any foreign connection_ids already spliced into the list stores. */
export function visibleListConnectionIds(activeConnectionId: null | string): Set<null | string> {
  const visible = new Set<null | string>([normalizeChangeConnectionId(activeConnectionId)])

  if (!$sessionListSpansProfiles.get()) {
    return visible
  }

  for (const entry of $connectionsRegistry.get()?.connections ?? []) {
    visible.add(normalizeChangeConnectionId(entry.id))
  }

  for (const slice of [$sessions.get(), $messagingSessions.get(), $cronSessions.get()]) {
    for (const row of slice) {
      if (row.connection_id) {
        visible.add(normalizeChangeConnectionId(row.connection_id))
      }
    }
  }

  return visible
}

export function matchingBatchEntries(
  batch: MergedSessionsChangeBatch,
  connections: ReadonlySet<null | string>,
  profileScope: string
): { entries: MergedOwnerSessionsDelta[]; fullRefresh: boolean; treeChanged: boolean } {
  if (batch.unscoped) {
    return { entries: [], fullRefresh: true, treeChanged: true }
  }

  let fullRefresh = false
  let treeChanged = false

  for (const conn of connections) {
    if (batch.unscopedConnections.has(conn)) {
      fullRefresh = true
      treeChanged = true
    }
  }

  const allProfiles = profileScope === 'all' || profileScope === ALL_PROFILES
  const targetProfile = normalizeChangeProfile(profileScope)
  const entries: MergedOwnerSessionsDelta[] = []

  for (const entry of batch.byOwner.values()) {
    if (!connections.has(normalizeChangeConnectionId(entry.connectionId))) {
      continue
    }

    if (!allProfiles && normalizeChangeProfile(entry.profile) !== targetProfile) {
      continue
    }

    entries.push(entry)
    fullRefresh ||= entry.fullRefresh
    treeChanged ||= entry.treeChanged
  }

  return { entries, fullRefresh, treeChanged }
}

export function batchTouchesSession(
  batch: MergedSessionsChangeBatch,
  connectionId: null | string,
  profile: string,
  storedSessionId: string
): boolean {
  const normConn = normalizeChangeConnectionId(connectionId)

  if (batch.unscoped || batch.unscopedConnections.has(normConn)) {
    return true
  }

  const targetProfile = normalizeChangeProfile(profile)

  for (const entry of batch.byOwner.values()) {
    if (
      !changeNoticeConnectionMatches(entry.connectionId, connectionId) ||
      normalizeChangeProfile(entry.profile) !== targetProfile
    ) {
      continue
    }

    if (entry.fullRefresh || entry.sessionIds.has(storedSessionId) || entry.deletedIds.has(storedSessionId)) {
      return true
    }
  }

  return false
}
