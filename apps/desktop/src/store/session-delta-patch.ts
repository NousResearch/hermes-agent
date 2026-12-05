import { getSession, type ProfileScope, type SessionInfo } from '@/hermes'
import { sameCronSignature } from '@/lib/session-signatures'
import { isMessagingSource, normalizeSessionSource } from '@/lib/session-source'
import {
  $gatewayBootGeneration,
  changeNoticeConnectionMatches,
  changeNoticeOwnerKey,
  type MergedOwnerSessionsDelta,
  normalizeChangeProfile
} from '@/store/live-sync'
import { patchPortalProjectSessionRow, removePortalProjectSessionRow } from '@/store/portal-projects'
import { captureMembershipWriteEpoch, keepLandedPortalMemberships } from '@/store/portal-projects-sync'
import { patchProjectTreeSessionRow, removeProjectTreeSessionRow } from '@/store/projects'
import {
  $cronSessions,
  $messagingSessions,
  $sessions,
  sessionMatchesStoredId,
  setCronSessions,
  setMessagingSessions,
  setSessions
} from '@/store/session'
import {
  $removedSessionIds,
  captureSessionTombstoneGenerations,
  tombstoneLifecycleChanged,
  tombstoneRowIds
} from '@/store/session-removal'
import { $archivedSessions } from '@/store/sidebar-archive'

const NON_SIDEBAR_LOCAL_SOURCES = new Set(['acp', 'kanban', 'oneshot', 'subagent', 'tool'])
const MAX_DELTA_FENCE_KEYS = 2048
const deltaWriteEpochBySession = new Map<string, number>()
const ownerFullRefreshEpoch = new Map<string, number>()
let globalFullRefreshEpoch = 0

function deltaFenceKey(owner: { connectionId: null | string; profile: string }, sessionId: string): string {
  return `${changeNoticeOwnerKey(owner.connectionId, owner.profile)}\u0000${sessionId}`
}

/** Fence out any already-in-flight single-row delta GETs before starting a full
 *  session list refresh so a slower pre-refresh GET cannot reinsert a deleted row
 *  or overwrite fresh rows after the full refresh lands. */
export function invalidateSessionDeltaWrites(
  owners?: readonly { connectionId: null | string; profile: string }[]
): void {
  if (!owners || owners.length === 0) {
    globalFullRefreshEpoch += 1

    return
  }

  for (const owner of owners) {
    const key = changeNoticeOwnerKey(owner.connectionId, owner.profile)
    ownerFullRefreshEpoch.set(key, (ownerFullRefreshEpoch.get(key) ?? 0) + 1)
  }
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

function isDeltaWriteCurrent(
  owner: { connectionId: null | string; profile: string },
  sessionId: string,
  expectedEpoch: number,
  expectedBootGeneration: number,
  expectedGlobalRefreshEpoch: number,
  expectedOwnerRefreshEpoch: number
): boolean {
  const ownerKey = changeNoticeOwnerKey(owner.connectionId, owner.profile)

  return (
    $gatewayBootGeneration.get() === expectedBootGeneration &&
    globalFullRefreshEpoch === expectedGlobalRefreshEpoch &&
    (ownerFullRefreshEpoch.get(ownerKey) ?? 0) === expectedOwnerRefreshEpoch &&
    deltaWriteEpochBySession.get(deltaFenceKey(owner, sessionId)) === expectedEpoch
  )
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

function removeSessionEverywhere(
  owner: { connectionId: null | string; profile: string },
  sessionId: string,
  includeArchived = false
): boolean {
  removeFromSlice(setSessions, owner, sessionId)
  removeFromSlice(setMessagingSessions, owner, sessionId)
  removeFromSlice(setCronSessions, owner, sessionId)
  removePortalProjectSessionRow(owner, sessionId)
  removeProjectTreeSessionRow(owner, sessionId)

  return includeArchived ? removeFromArchivedSlice(owner, sessionId) : false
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
      Boolean(a.pinned) !== Boolean(b.pinned) ||
      Boolean(a.archived) !== Boolean(b.archived) ||
      Boolean(a.is_active) !== Boolean(b.is_active) ||
      (a.project_id ?? null) !== (b.project_id ?? null)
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
  fetched: SessionInfo & { last_read_at?: null | number },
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
  const fallbackLastActive = Math.max(
    Number(existing?.last_active || 0),
    Number(fetched.last_active || 0),
    Number(raw.last_activity_at || 0),
    Number(fetched.ended_at || 0),
    Number(fetched.started_at || 0)
  )
  const nowSec = Date.now() / 1000
  const isActive =
    fetched.is_active !== undefined
      ? Boolean(fetched.is_active)
      : fetched.ended_at == null && nowSec - fallbackLastActive < 300
  const unread = derivePatchedUnread(raw, existing, fallbackLastActive)
  const stampedConnectionId =
    owner.connectionId ?? (activeConnectionId && activeConnectionId !== 'local' ? 'local' : null)

  return {
    ...(existing ?? {}),
    ...fetched,
    ...(stampedConnectionId && !fetched.connection_id ? { connection_id: stampedConnectionId } : {}),
    archived: Boolean(fetched.archived),
    is_active: isActive,
    is_default_profile: profile === 'default',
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

export interface SessionDeltaPatchResult {
  fallbackToFullRefresh: boolean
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

function shouldRemoveFromSidebar(row: SessionInfo, hidden: boolean): boolean {
  return Boolean(row.archived || hidden || row.is_internal_child || (row.message_count ?? 0) < 1 || rowIsTombstoned(row))
}

function routePatchedSessionRow(
  owner: { connectionId: null | string; profile: string },
  row: SessionInfo,
  existing: SessionInfo | undefined,
  hidden: boolean
): SessionDeltaPatchResult {
  const wasArchived = !row.archived && removeFromArchivedSlice(owner, row.id)
  const touchedArchived = Boolean(row.archived || wasArchived)

  if (shouldRemoveFromSidebar(row, hidden)) {
    removeSessionEverywhere(owner, row.id, !row.archived)

    return { fallbackToFullRefresh: false, touchedArchived }
  }

  const source = normalizeSessionSource(row.source ?? '')

  if (source && NON_SIDEBAR_LOCAL_SOURCES.has(source)) {
    return { fallbackToFullRefresh: false, touchedArchived }
  }

  // A brand-new untitled chat needs its first-message preview from the list endpoint.
  if (!existing && !row.title?.trim() && !row.preview?.trim()) {
    return { fallbackToFullRefresh: true, touchedArchived }
  }

  if (source === 'cron') {
    upsertInSlice(setCronSessions, owner, row)
  } else if (isMessagingSource(source)) {
    upsertInSlice(setMessagingSessions, owner, row)
  } else {
    upsertInSlice(setSessions, owner, row)
    patchPortalProjectSessionRow(owner, row)
    patchProjectTreeSessionRow(owner, row)
  }

  return { fallbackToFullRefresh: false, touchedArchived }
}

async function applySingleSessionDelta(
  owner: { connectionId: null | string; profile: string },
  sessionId: string,
  activeConnectionId: null | string
): Promise<SessionDeltaPatchResult> {
  const bootGeneration = $gatewayBootGeneration.get()
  const refreshEpoch = globalFullRefreshEpoch
  const ownerRefreshEpoch = ownerFullRefreshEpoch.get(changeNoticeOwnerKey(owner.connectionId, owner.profile)) ?? 0
  const writeEpoch = advanceDeltaWriteFence(owner, sessionId)
  const tombstoneSnapshot = captureSessionTombstoneGenerations()
  const membershipEpoch = captureMembershipWriteEpoch()
  const existing = findExistingRow(owner, sessionId)
  let fetched: SessionInfo

  try {
    fetched = await getSession(sessionId, fetchScopeFor(owner, activeConnectionId))
  } catch (err) {
    if (!isDeltaWriteCurrent(owner, sessionId, writeEpoch, bootGeneration, refreshEpoch, ownerRefreshEpoch)) {
      return { fallbackToFullRefresh: false, touchedArchived: false }
    }

    if (isNotFoundError(err)) {
      const removedArchived = removeSessionEverywhere(owner, sessionId, true)

      return { fallbackToFullRefresh: false, touchedArchived: removedArchived }
    }

    return { fallbackToFullRefresh: true, touchedArchived: false }
  }

  if (!isDeltaWriteCurrent(owner, sessionId, writeEpoch, bootGeneration, refreshEpoch, ownerRefreshEpoch)) {
    return { fallbackToFullRefresh: false, touchedArchived: false }
  }

  if (!fetched || typeof fetched !== 'object') {
    return { fallbackToFullRefresh: true, touchedArchived: false }
  }

  const raw = fetched as SessionInfo & { end_reason?: null | string; hidden?: boolean | number }

  if (raw.end_reason === 'compression' || (fetched.parent_session_id && !existing)) {
    return { fallbackToFullRefresh: true, touchedArchived: false }
  }

  const normalized = normalizePatchedRow(fetched, existing, owner, activeConnectionId)

  if (tombstoneLifecycleChanged(tombstoneSnapshot, [sessionId, ...tombstoneRowIds(normalized)])) {
    return { fallbackToFullRefresh: false, touchedArchived: false }
  }

  const [row] = keepLandedPortalMemberships([normalized], membershipEpoch)

  return routePatchedSessionRow(owner, row, existing, Boolean(raw.hidden))
}

/** Apply targeted in-order S5 `sessions.changed` deltas by fetching only the named chat rows
 *  via `GET /api/sessions/{id}` and patching `$sessions`, `$messagingSessions`, `$cronSessions`,
 *  `$portalProjectSessions`, and `$projectTree` in place. Falls back cleanly to a full refresh
 *  on network error, lineage compression rotation, or a brand-new untitled row lacking preview. */
export async function applySessionsChangeDelta(
  entries: readonly MergedOwnerSessionsDelta[],
  activeConnectionId: null | string
): Promise<SessionDeltaPatchResult> {
  let touchedArchived = false

  for (const entry of entries) {
    const owner = { connectionId: entry.connectionId, profile: entry.profile }

    for (const deletedId of entry.deletedIds) {
      advanceDeltaWriteFence(owner, deletedId)
      touchedArchived = removeSessionEverywhere(owner, deletedId, true) || touchedArchived
    }

    for (const sessionId of entry.sessionIds) {
      if (entry.deletedIds.has(sessionId)) {
        continue
      }

      const single = await applySingleSessionDelta(owner, sessionId, activeConnectionId)
      touchedArchived ||= single.touchedArchived

      if (single.fallbackToFullRefresh) {
        return { fallbackToFullRefresh: true, touchedArchived }
      }
    }
  }

  return { fallbackToFullRefresh: false, touchedArchived }
}
