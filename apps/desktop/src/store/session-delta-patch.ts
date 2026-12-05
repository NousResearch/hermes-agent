import type { SidebarProjectTree } from '@/app/chat/sidebar/projects/workspace-groups'
import { getSession, type ProfileScope, type SessionInfo } from '@/hermes'
import { sameCronSignature } from '@/lib/session-signatures'
import { isMessagingSource, normalizeSessionSource } from '@/lib/session-source'
import {
  changeNoticeConnectionMatches,
  changeNoticeOwnerKey,
  normalizeChangeConnectionId,
  normalizeChangeProfile
} from '@/store/change-notice-keys'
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
import { updateProjectTreeForOwner } from '@/store/projects'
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
import { $sessionListSpansProfiles } from '@/store/shell-policy'
import { $archivedSessions } from '@/store/sidebar-archive'

// Sources excluded from flat Recents; `acp` remains eligible in backend project
// trees (`tui_gateway/methods_projects.py:_PROJECT_TREE_EXCLUDED_SOURCES`), while
// worker/one-shot/internal sources are excluded from both Recents and projects.
const NON_SIDEBAR_LOCAL_SOURCES = new Set(['acp', 'kanban', 'oneshot', 'subagent', 'tool'])
const NON_PROJECT_LOCAL_SOURCES = new Set(['kanban', 'oneshot', 'subagent', 'tool'])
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

const DEFAULT_PROJECT_PREVIEW_CAP = 5

function projectNodeMatchesOwner(
  project: SidebarProjectTree,
  owner: { connectionId: null | string; profile: string }
): boolean {
  if (project.connectionId && !changeNoticeConnectionMatches(project.connectionId, owner.connectionId)) {
    return false
  }

  if (project.profile) {
    return normalizeChangeProfile(project.profile) === normalizeChangeProfile(owner.profile)
  }

  const sampleRow = project.previewSessions?.[0] ?? project.repos[0]?.groups[0]?.sessions[0]

  return sampleRow ? rowMatchesOwner(sampleRow, owner) : true
}

function upsertProjectPreviewRow(
  project: SidebarProjectTree,
  owner: { connectionId: null | string; profile: string },
  updated: SessionInfo,
  claimedByProject: boolean
): SessionInfo[] | undefined {
  const prev = project.previewSessions
  const existingIndex = prev
    ? prev.findIndex(row => sessionMatchesStoredId(row, updated.id) && rowMatchesOwner(row, owner))
    : -1

  if (existingIndex < 0 && !claimedByProject) {
    return prev
  }

  const base = prev ?? []
  const merged =
    existingIndex >= 0
      ? base.map((row, idx) => (idx === existingIndex ? { ...row, ...updated } : row))
      : [...base, updated]
  merged.sort((a, b) => recencyOf(b) - recencyOf(a))

  const cap =
    base.length > 0
      ? project.sessionCount > base.length
        ? base.length
        : Math.max(base.length, DEFAULT_PROJECT_PREVIEW_CAP)
      : DEFAULT_PROJECT_PREVIEW_CAP

  return merged.slice(0, cap)
}

function mapProjectRepos(
  repos: SidebarProjectTree['repos'],
  transformList: (list: SessionInfo[]) => SessionInfo[]
): { changed: boolean; repos: SidebarProjectTree['repos'] } {
  let anyChanged = false
  const nextRepos = repos.map(repo => {
    let repoChanged = false
    const groups = repo.groups.map(group => {
      if (!group.sessions.length) {
        return group
      }

      const sessions = transformList(group.sessions)

      if (sessions === group.sessions) {
        return group
      }

      repoChanged = true
      anyChanged = true

      return { ...group, sessions }
    })

    return repoChanged ? { ...repo, groups } : repo
  })

  return { changed: anyChanged, repos: anyChanged ? nextRepos : repos }
}

function patchProjectTreeSessionRow(
  owner: { connectionId: null | string; profile: string },
  updated: SessionInfo
): boolean {
  const bumpedLastActive = recencyOf(updated)

  return updateProjectTreeForOwner(owner, current => {
    let changedAny = false
    const next = current.map(project => {
      const claimed = Boolean(
        project.sessionIds?.some(id => sessionMatchesStoredId(updated, id)) && projectNodeMatchesOwner(project, owner)
      )
      const previewSessions = upsertProjectPreviewRow(project, owner, updated, claimed)
      const shelfSessions = project.shelfSessions?.length
        ? (() => {
            let changed = false
            const out = project.shelfSessions.map(row => {
              if (!sessionMatchesStoredId(row, updated.id) || !rowMatchesOwner(row, owner)) {
                return row
              }

              changed = true

              return { ...row, ...updated }
            })

            return changed ? out : project.shelfSessions
          })()
        : project.shelfSessions
      const mapped = mapProjectRepos(project.repos, list => {
        let changed = false
        const out = list.map(row => {
          if (!sessionMatchesStoredId(row, updated.id) || !rowMatchesOwner(row, owner)) {
            return row
          }

          changed = true

          return { ...row, ...updated }
        })

        return changed ? out : list
      })
      const nextLastActive =
        bumpedLastActive &&
        (previewSessions !== project.previewSessions ||
          shelfSessions !== project.shelfSessions ||
          mapped.changed ||
          claimed)
          ? Math.max(project.lastActive ?? 0, bumpedLastActive)
          : project.lastActive

      if (
        previewSessions === project.previewSessions &&
        shelfSessions === project.shelfSessions &&
        !mapped.changed &&
        nextLastActive === project.lastActive
      ) {
        return project
      }

      changedAny = true

      return {
        ...project,
        ...(nextLastActive !== undefined ? { lastActive: nextLastActive } : {}),
        ...(previewSessions ? { previewSessions } : {}),
        ...(shelfSessions ? { shelfSessions } : {}),
        repos: mapped.repos
      }
    })

    return changedAny ? next : current
  })
}

function removeProjectTreeSessionRow(
  owner: { connectionId: null | string; profile: string },
  sessionId: string
): boolean {
  const stripRow = (list: SessionInfo[], evictedKeys?: Set<string>) => {
    const kept = list.filter(row => {
      if (!(sessionMatchesStoredId(row, sessionId) && rowMatchesOwner(row, owner))) {
        return true
      }

      evictedKeys?.add(row._lineage_root_id || row.id)

      return false
    })

    return kept.length === list.length ? list : kept
  }

  return updateProjectTreeForOwner(owner, current => {
    let changedAny = false
    const next = current.map(project => {
      const removedInProject = new Set<string>()
      const previewSessions = project.previewSessions?.length
        ? stripRow(project.previewSessions, removedInProject)
        : project.previewSessions
      const shelfSessions = project.shelfSessions?.length
        ? stripRow(project.shelfSessions, removedInProject)
        : project.shelfSessions

      let reposChanged = false
      const nextRepos = project.repos.map(repo => {
        const removedInRepo = new Set<string>()
        let repoChanged = false
        const groups = repo.groups.map(group => {
          const removedInGroup = new Set<string>()
          const sessions = stripRow(group.sessions, removedInGroup)

          if (sessions === group.sessions) {
            return group
          }

          repoChanged = true
          reposChanged = true

          for (const key of removedInGroup) {
            removedInRepo.add(key)
            removedInProject.add(key)
          }

          return {
            ...group,
            ...(typeof group.sessionCount === 'number'
              ? { sessionCount: Math.max(0, group.sessionCount - removedInGroup.size) }
              : {}),
            sessions
          }
        })

        if (!repoChanged) {
          return repo
        }

        return {
          ...repo,
          groups,
          sessionCount: Math.max(0, repo.sessionCount - removedInRepo.size)
        }
      })

      const nextSessionIds =
        project.sessionIds?.length && projectNodeMatchesOwner(project, owner)
          ? project.sessionIds.filter(id => id !== sessionId)
          : project.sessionIds
      const idsChanged = nextSessionIds !== project.sessionIds && nextSessionIds?.length !== project.sessionIds?.length

      if (
        previewSessions === project.previewSessions &&
        shelfSessions === project.shelfSessions &&
        !reposChanged &&
        !idsChanged
      ) {
        return project
      }

      const projectRemovedCount = removedInProject.size > 0 ? removedInProject.size : idsChanged ? 1 : 0
      changedAny = true

      return {
        ...project,
        ...(previewSessions ? { previewSessions } : {}),
        ...(shelfSessions ? { shelfSessions } : {}),
        ...(idsChanged && nextSessionIds ? { sessionIds: nextSessionIds } : {}),
        repos: reposChanged ? nextRepos : project.repos,
        sessionCount: Math.max(0, project.sessionCount - projectRemovedCount)
      }
    })

    return changedAny ? next : current
  })
}

function removeSessionEverywhere(
  owner: { connectionId: null | string; profile: string },
  sessionId: string,
  includeArchived = false,
  allow: AllowedDeltaTargets = ALL_DELTA_TARGETS
): boolean {
  if (allow.recents) {
    removeFromSlice(setSessions, owner, sessionId)
  }

  if (allow.cron) {
    removeFromSlice(setCronSessions, owner, sessionId)
  }

  if (allow.messaging) {
    removeFromSlice(setMessagingSessions, owner, sessionId)
  }

  if (allow.projectTree) {
    removeProjectTreeSessionRow(owner, sessionId)
  }

  removePortalProjectSessionRow(owner, sessionId, allow.isPortalProjectCurrent)

  if (!includeArchived || !allow.archived) {
    return false
  }

  return removeFromArchivedSlice(owner, sessionId)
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

    if (Boolean(a.unread) !== Boolean(b.unread) || Boolean(a.is_active) !== Boolean(b.is_active)) {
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

function resolvePatchedLastActive(
  fetched: SessionInfo & { last_activity_at?: number },
  existing: SessionInfo | undefined
): number {
  return Math.max(
    Number(existing?.last_active || 0),
    Number(fetched.last_active || 0),
    Number(fetched.last_activity_at || 0),
    Number(fetched.ended_at || 0),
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
  const unread = derivePatchedUnread(raw, existing, fallbackLastActive)
  const stampedConnectionId = resolvePatchedConnectionId(fetched, owner, activeConnectionId)

  return {
    ...(existing ?? {}),
    ...fetched,
    ...(stampedConnectionId ? { connection_id: stampedConnectionId } : {}),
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
  allow: AllowedDeltaTargets
): void {
  if (destination !== 'recents') {
    if (allow.recents) {
      removeFromSlice(setSessions, owner, sessionId)
    }

    if (allow.projectTree) {
      removeProjectTreeSessionRow(owner, sessionId)
    }

    removePortalProjectSessionRow(owner, sessionId, allow.isPortalProjectCurrent)
  }

  if (destination !== 'cron' && allow.cron) {
    removeFromSlice(setCronSessions, owner, sessionId)
  }

  if (destination !== 'messaging' && allow.messaging) {
    removeFromSlice(setMessagingSessions, owner, sessionId)
  }
}

function routeNonSidebarLocalSource(
  owner: { connectionId: null | string; profile: string },
  row: SessionInfo,
  source: string,
  allow: AllowedDeltaTargets
): void {
  if (NON_PROJECT_LOCAL_SOURCES.has(source)) {
    removeSessionEverywhere(owner, row.id, false, allow)

    return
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

  patchPortalProjectSessionRow(owner, row, allow.isPortalProjectCurrent)

  if (allow.projectTree) {
    patchProjectTreeSessionRow(owner, row)
  }
}

function upsertInDestinationSlice(
  owner: { connectionId: null | string; profile: string },
  row: SessionInfo,
  destination: 'cron' | 'messaging' | 'recents',
  allow: AllowedDeltaTargets
): void {
  if (destination === 'cron') {
    if (allow.cron) {
      upsertInSlice(setCronSessions, owner, row)
    }

    return
  }

  if (destination === 'messaging') {
    if (allow.messaging) {
      upsertInSlice(setMessagingSessions, owner, row)
    }

    return
  }

  if (allow.recents) {
    upsertInSlice(setSessions, owner, row)
  }

  patchPortalProjectSessionRow(owner, row, allow.isPortalProjectCurrent)

  if (allow.projectTree) {
    patchProjectTreeSessionRow(owner, row)
  }
}

function routePatchedSessionRow(
  owner: { connectionId: null | string; profile: string },
  row: SessionInfo,
  existing: SessionInfo | undefined,
  hidden: boolean,
  allow: AllowedDeltaTargets
): SessionDeltaPatchResult {
  const touchedArchived = reconcileArchivedForDelta(owner, row, allow.archived)

  if (shouldRemoveFromSidebar(row, hidden)) {
    removeSessionEverywhere(owner, row.id, !row.archived, allow)

    return { fallbackToFullRefresh: false, touchedArchived }
  }

  const source = normalizeSessionSource(row.source ?? '')

  if (source && NON_SIDEBAR_LOCAL_SOURCES.has(source)) {
    routeNonSidebarLocalSource(owner, row, source, allow)

    return { fallbackToFullRefresh: false, touchedArchived }
  }

  const destination: 'cron' | 'messaging' | 'recents' =
    source === 'cron' ? 'cron' : isMessagingSource(source) ? 'messaging' : 'recents'

  removeFromNonTargetSlices(owner, row.id, destination, allow)

  // A brand-new untitled chat needs its first-message preview from the list endpoint,
  // unless a fresher refresh for that destination slice has already fenced this owner.
  if (!existing && !row.title?.trim() && !row.preview?.trim()) {
    const destinationAllowed =
      destination === 'cron' ? allow.cron : destination === 'messaging' ? allow.messaging : allow.recents

    return { fallbackToFullRefresh: destinationAllowed, touchedArchived }
  }

  upsertInDestinationSlice(owner, row, destination, allow)

  return { fallbackToFullRefresh: false, touchedArchived }
}

function anyListTargetAllowed(allow: AllowedDeltaTargets): boolean {
  return allow.recents || allow.cron || allow.messaging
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
        return { fallbackToFullRefresh: false, touchedArchived: false }
      }

      const allow = allowedTargetsFor(owner, stamp, sessionId)

      if (isNotFoundError(err)) {
        const removedArchived = removeSessionEverywhere(owner, sessionId, true, allow)

        return { fallbackToFullRefresh: false, touchedArchived: removedArchived }
      }

      return { fallbackToFullRefresh: anyListTargetAllowed(allow), touchedArchived: false }
    }

    if (!isCoreDeltaWriteCurrent(owner, sessionId, stamp)) {
      return { fallbackToFullRefresh: false, touchedArchived: false }
    }

    const allow = allowedTargetsFor(owner, stamp, sessionId)

    if (!fetched || typeof fetched !== 'object') {
      return { fallbackToFullRefresh: anyListTargetAllowed(allow), touchedArchived: false }
    }

    const raw = fetched as SessionInfo & { end_reason?: null | string; hidden?: boolean | number }

    if (raw.end_reason === 'compression' || (fetched.parent_session_id && !existing)) {
      return { fallbackToFullRefresh: anyListTargetAllowed(allow), touchedArchived: false }
    }

    const normalized = normalizePatchedRow(fetched, existing, owner, activeConnectionId)

    if (tombstoneLifecycleChanged(tombstoneSnapshot, [sessionId, ...tombstoneRowIds(normalized)])) {
      return { fallbackToFullRefresh: false, touchedArchived: false }
    }

    const [row] = keepLandedPortalMemberships([normalized], membershipEpoch)

    return routePatchedSessionRow(owner, row, existing, Boolean(raw.hidden), allow)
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
  let touchedArchived = false

  for (const entry of entries) {
    const owner = { connectionId: entry.connectionId, profile: entry.profile }

    for (const deletedId of entry.deletedIds) {
      if ($gatewayBootGeneration.get() !== batchBootGeneration) {
        return { fallbackToFullRefresh: false, touchedArchived: false }
      }

      advanceDeltaWriteFence(owner, deletedId)
      touchedArchived = removeSessionEverywhere(owner, deletedId, true) || touchedArchived
    }

    for (const sessionId of entry.sessionIds) {
      if (entry.deletedIds.has(sessionId)) {
        continue
      }

      if ($gatewayBootGeneration.get() !== batchBootGeneration) {
        return { fallbackToFullRefresh: false, touchedArchived: false }
      }

      const single = await applySingleSessionDelta(owner, sessionId, activeConnectionId, batchBootGeneration)

      if ($gatewayBootGeneration.get() !== batchBootGeneration) {
        return { fallbackToFullRefresh: false, touchedArchived: false }
      }

      touchedArchived ||= single.touchedArchived

      if (single.fallbackToFullRefresh) {
        return { fallbackToFullRefresh: true, touchedArchived }
      }
    }
  }

  return { fallbackToFullRefresh: false, touchedArchived }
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
