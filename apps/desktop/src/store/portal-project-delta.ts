/** In-place single-row delta patchers for `$portalProjectSessions` (HADESK-357),
 *  kept out of `portal-projects.ts` so steady-state S5 deltas stay separate from
 *  project CRUD and paging state. */
import type { SessionInfo } from '@/hermes'
import { agentSidebarKey, type AgentSidebarOwner } from '@/store/agent-sidebar-preferences'
import {
  $portalAgentProjects,
  $portalLocalProjectSessions,
  $portalNonExplicitShelfSessions,
  $portalProjectSessions,
  type PortalProjectBackendSessions,
  portalProjectCacheKey,
  resolvePortalProjectForSession
} from '@/store/portal-projects'
import {
  $portalCarriedSessions,
  $portalNoProjectPreviewSessions,
  forgetPortalDetachedSessions
} from '@/store/portal-projects-carried'
import { sessionMatchesStoredId } from '@/store/session'
import { tombstoneRowIds } from '@/store/session-removal'

function recencyOf(row: SessionInfo): number {
  return Number(row.last_active || row.started_at || 0)
}

function isPortalEntryTruncated(entry: PortalProjectBackendSessions): boolean {
  return Boolean(
    entry.hasMore === true || entry.hasMore === null || entry.sessionIds.length < entry.sessionCount
  )
}

function resolveStalePortalProjectIds(
  owner: AgentSidebarOwner,
  updated: SessionInfo,
  truncatedProjectIds: readonly string[]
): string[] {
  if (!truncatedProjectIds.length) {
    return []
  }

  const agentProjects = $portalAgentProjects.get()[agentSidebarKey(owner)]

  if (!agentProjects?.projects.length) {
    return []
  }

  const resolvedOwner = resolvePortalProjectForSession(agentProjects, updated)

  return resolvedOwner && truncatedProjectIds.includes(resolvedOwner) ? [resolvedOwner] : []
}

function mergePatchedRow(existing: SessionInfo, updated: SessionInfo): SessionInfo {
  const merged: SessionInfo = { ...existing, ...updated }

  if (!updated.preview?.trim() && existing.preview?.trim()) {
    merged.preview = existing.preview
  }

  return merged
}

function patchPortalEntry(
  entry: PortalProjectBackendSessions,
  updated: SessionInfo,
  explicitMatch: boolean
): { changed: boolean; matched: boolean; nextEntry: PortalProjectBackendSessions } {
  let matched = false
  let sessions = entry.sessions

  if (entry.sessions) {
    let foundInSessions = false
    const mapped = entry.sessions.map(row => {
      if (row.id !== updated.id && row._lineage_root_id !== updated.id) {
        return row
      }

      foundInSessions = true
      matched = true

      return mergePatchedRow(row, updated)
    })

    if (foundInSessions) {
      sessions = mapped
    } else if (explicitMatch) {
      matched = true
      sessions = [...entry.sessions, updated].sort((a, b) => recencyOf(b) - recencyOf(a))
    }
  }

  let shelfChanged = false
  const shelfSessions = entry.shelfSessions?.length
    ? entry.shelfSessions.map(row => {
        if (row.id !== updated.id && row._lineage_root_id !== updated.id) {
          return row
        }

        shelfChanged = true
        matched = true

        return mergePatchedRow(row, updated)
      })
    : entry.shelfSessions

  if (!matched) {
    return { changed: false, matched: false, nextEntry: entry }
  }

  const sessionIds =
    explicitMatch && !entry.sessionIds.includes(updated.id) ? [...entry.sessionIds, updated.id] : entry.sessionIds

  return {
    changed: sessions !== entry.sessions || shelfChanged || sessionIds !== entry.sessionIds,
    matched: true,
    nextEntry: {
      ...entry,
      ...(shelfChanged ? { shelfSessions } : {}),
      sessionIds,
      sessions
    }
  }
}

function patchNonExplicitShelfRow(
  owner: AgentSidebarOwner,
  updated: SessionInfo,
  isProjectCurrent?: (projectId: string) => boolean
): boolean {
  if (isProjectCurrent && !isProjectCurrent('__no_project__')) {
    return false
  }

  const shelfOwnerKey = agentSidebarKey(owner)
  const nonExplicit = $portalNonExplicitShelfSessions.get()
  const ownerShelf = nonExplicit[shelfOwnerKey]

  if (!ownerShelf?.length) {
    return false
  }

  let shelfChanged = false
  const nextShelf = ownerShelf.map(row => {
    if (row.id !== updated.id && row._lineage_root_id !== updated.id) {
      return row
    }

    shelfChanged = true

    return mergePatchedRow(row, updated)
  })

  if (shelfChanged) {
    $portalNonExplicitShelfSessions.set({ ...nonExplicit, [shelfOwnerKey]: nextShelf })
  }

  return shelfChanged
}

function patchNoProjectPreviewRow(
  owner: AgentSidebarOwner,
  updated: SessionInfo,
  isProjectCurrent?: (projectId: string) => boolean
): boolean {
  if (isProjectCurrent && !isProjectCurrent('__no_project__')) {
    return false
  }

  const ownerKey = agentSidebarKey(owner)
  const all = $portalNoProjectPreviewSessions.get()
  const rows = all[ownerKey]

  if (!rows?.length) {
    return false
  }

  const assignedElsewhere = typeof updated.project_id === 'string' && updated.project_id !== ''
  let changed = false
  const nextRows: SessionInfo[] = []

  for (const row of rows) {
    if (row.id !== updated.id && row._lineage_root_id !== updated.id) {
      nextRows.push(row)
      continue
    }

    changed = true

    if (!assignedElsewhere && !updated.archived && !updated.hidden) {
      nextRows.push(mergePatchedRow(row, updated))
    }
  }

  if (changed) {
    $portalNoProjectPreviewSessions.set({ ...all, [ownerKey]: nextRows })
  }

  return changed
}

function patchLocalProjectRows(owner: AgentSidebarOwner, updated: SessionInfo): boolean {
  const prefix = `${agentSidebarKey(owner)}::`
  const cache = $portalLocalProjectSessions.get()
  const assignedBackend = typeof updated.project_id === 'string' && updated.project_id !== ''
  let nextCache: Record<string, (typeof cache)[string]> | null = null

  for (const [key, entry] of Object.entries(cache)) {
    if (!key.startsWith(prefix) || !entry.rows.length) {
      continue
    }

    let changed = false
    const nextRows: typeof entry.rows = []

    for (const item of entry.rows) {
      if (item.filedId !== updated.id && item.row.id !== updated.id && item.row._lineage_root_id !== updated.id) {
        nextRows.push(item)
        continue
      }

      changed = true

      if (!assignedBackend && !updated.archived && !updated.hidden) {
        nextRows.push({ ...item, row: mergePatchedRow(item.row, updated) })
      }
    }

    if (changed) {
      nextCache ??= { ...cache }
      nextCache[key] = { ...entry, rows: nextRows }
    }
  }

  if (!nextCache) {
    return false
  }

  $portalLocalProjectSessions.set(nextCache)

  return true
}

function patchCarriedSessionRow(owner: AgentSidebarOwner, updated: SessionInfo): boolean {
  const ownerKey = agentSidebarKey(owner)
  const carried = $portalCarriedSessions.get()
  const assignedBackend = typeof updated.project_id === 'string' && updated.project_id !== ''
  let nextCarried: Record<string, (typeof carried)[string]> | null = null
  const forgetIds: string[] = []

  for (const [key, entry] of Object.entries(carried)) {
    if (entry.agent !== ownerKey || !sessionMatchesStoredId(entry.row, updated.id)) {
      continue
    }

    nextCarried ??= { ...carried }

    if (updated.archived || updated.hidden) {
      delete nextCarried[key]
      forgetIds.push(updated.id, ...tombstoneRowIds(entry.row))
    } else {
      nextCarried[key] = { ...entry, row: mergePatchedRow(entry.row, updated) }

      if (assignedBackend) {
        forgetIds.push(updated.id, ...tombstoneRowIds(entry.row))
      }
    }
  }

  if (!nextCarried) {
    return false
  }

  $portalCarriedSessions.set(nextCarried)

  if (forgetIds.length > 0) {
    forgetPortalDetachedSessions(owner, forgetIds)
  }

  return true
}

function removeLocalProjectAndCarriedRows(owner: AgentSidebarOwner, sessionId: string): boolean {
  const ownerKey = agentSidebarKey(owner)
  const prefix = `${ownerKey}::`
  const cache = $portalLocalProjectSessions.get()
  let nextCache: Record<string, (typeof cache)[string]> | null = null

  for (const [key, entry] of Object.entries(cache)) {
    if (!key.startsWith(prefix) || !entry.rows.length) {
      continue
    }

    const nextRows = entry.rows.filter(
      item => item.filedId !== sessionId && !sessionMatchesStoredId(item.row, sessionId)
    )

    if (nextRows.length !== entry.rows.length) {
      nextCache ??= { ...cache }
      nextCache[key] = { ...entry, rows: nextRows }
    }
  }

  if (nextCache) {
    $portalLocalProjectSessions.set(nextCache)
  }

  const carried = $portalCarriedSessions.get()
  let nextCarried: Record<string, (typeof carried)[string]> | null = null
  const forgetIds = [sessionId]

  for (const [key, entry] of Object.entries(carried)) {
    if (entry.agent === ownerKey && sessionMatchesStoredId(entry.row, sessionId)) {
      nextCarried ??= { ...carried }
      delete nextCarried[key]
      forgetIds.push(...tombstoneRowIds(entry.row))
    }
  }

  if (nextCarried) {
    $portalCarriedSessions.set(nextCarried)
  }

  forgetPortalDetachedSessions(owner, forgetIds)

  return Boolean(nextCache || nextCarried)
}

function removeNoProjectPreviewRow(
  ownerKey: string,
  sessionId: string,
  isProjectCurrent?: (projectId: string) => boolean
): boolean {
  if (isProjectCurrent && !isProjectCurrent('__no_project__')) {
    return false
  }

  const noProjectPreviews = $portalNoProjectPreviewSessions.get()
  const ownerPreview = noProjectPreviews[ownerKey]

  if (!ownerPreview?.length) {
    return false
  }

  const nextPreview = ownerPreview.filter(row => row.id !== sessionId && row._lineage_root_id !== sessionId)

  if (nextPreview.length === ownerPreview.length) {
    return false
  }

  $portalNoProjectPreviewSessions.set({ ...noProjectPreviews, [ownerKey]: nextPreview })

  return true
}

function removeSupplementalPortalRows(
  owner: AgentSidebarOwner,
  sessionId: string,
  isProjectCurrent?: (projectId: string) => boolean
): boolean {
  const shelfOwnerKey = agentSidebarKey(owner)
  let removed = false
  const nonExplicit = $portalNonExplicitShelfSessions.get()
  const ownerShelf = nonExplicit[shelfOwnerKey]

  if (ownerShelf?.length && (!isProjectCurrent || isProjectCurrent('__no_project__'))) {
    const nextShelf = ownerShelf.filter(row => row.id !== sessionId && row._lineage_root_id !== sessionId)

    if (nextShelf.length !== ownerShelf.length) {
      removed = true
      $portalNonExplicitShelfSessions.set({ ...nonExplicit, [shelfOwnerKey]: nextShelf })
    }
  }

  const previewRemoved = removeNoProjectPreviewRow(shelfOwnerKey, sessionId, isProjectCurrent)
  const localRemoved = removeLocalProjectAndCarriedRows(owner, sessionId)

  return removed || previewRemoved || localRemoved
}

/** Patch one updated session row across `owner`'s hydrated `$portalProjectSessions` lists
 *  in place for steady-state S5 deltas without refetching `projects.project_sessions`.
 *  Bubbles older page-2+ rows directly when `updated.project_id` names a hydrated project,
 *  and reports only the truncated folder/repo owner when an unclaimed row cannot be placed. */
export function patchPortalProjectSessionRow(
  owner: AgentSidebarOwner,
  updated: SessionInfo,
  isProjectCurrent?: (projectId: string) => boolean
): { matched: boolean; staleProjectIds: string[] } {
  const prefix = portalProjectCacheKey(owner, '')
  const current = $portalProjectSessions.get()
  const explicitProjectId = typeof updated.project_id === 'string' && updated.project_id ? updated.project_id : null
  let matched = false
  let changedAny = false
  const next = { ...current }
  const truncatedProjects: string[] = []

  for (const [key, entry] of Object.entries(current)) {
    if (!key.startsWith(prefix)) {
      continue
    }

    const projectId = key.slice(prefix.length)

    if (isProjectCurrent && !isProjectCurrent(projectId)) {
      continue
    }

    const explicitMatch = explicitProjectId === projectId

    if (entry.sessions !== null || entry.shelfSessions?.length) {
      const patched = patchPortalEntry(entry, updated, explicitMatch)

      if (patched.matched) {
        matched = true
      }

      if (patched.changed) {
        changedAny = true
        next[key] = patched.nextEntry
      }
    }

    if (entry.sessions !== null && isPortalEntryTruncated(entry)) {
      truncatedProjects.push(projectId)
    }
  }

  if (changedAny) {
    $portalProjectSessions.set(next)
  }

  if (patchNonExplicitShelfRow(owner, updated, isProjectCurrent)) {
    matched = true
  }

  if (patchNoProjectPreviewRow(owner, updated, isProjectCurrent)) {
    matched = true
  }

  if (patchLocalProjectRows(owner, updated)) {
    matched = true
  }

  if (patchCarriedSessionRow(owner, updated)) {
    matched = true
  }

  const staleProjectIds = matched ? [] : resolveStalePortalProjectIds(owner, updated, truncatedProjects)

  return { matched, staleProjectIds }
}

/** Remove one deleted/archived session row from `owner`'s hydrated `$portalProjectSessions` lists. */
export function removePortalProjectSessionRow(
  owner: AgentSidebarOwner,
  sessionId: string,
  isProjectCurrent?: (projectId: string) => boolean
): boolean {
  const prefix = portalProjectCacheKey(owner, '')
  const current = $portalProjectSessions.get()
  let removed = false
  const next = { ...current }

  for (const [key, entry] of Object.entries(current)) {
    if (!key.startsWith(prefix)) {
      continue
    }

    if (isProjectCurrent && !isProjectCurrent(key.slice(prefix.length))) {
      continue
    }

    const evictedMemberIds = new Set<string>([sessionId])
    const keepRow = (row: SessionInfo) => {
      if (row.id !== sessionId && row._lineage_root_id !== sessionId) {
        return true
      }

      evictedMemberIds.add(row.id)

      if (row._lineage_root_id) {
        evictedMemberIds.add(row._lineage_root_id)
      }

      return false
    }
    const sessions = entry.sessions ? entry.sessions.filter(keepRow) : entry.sessions
    const shelfSessions = entry.shelfSessions ? entry.shelfSessions.filter(keepRow) : entry.shelfSessions
    const sessionIds = entry.sessionIds.filter(id => !evictedMemberIds.has(id))
    const idRemoved = sessionIds.length !== entry.sessionIds.length
    const changed =
      (entry.sessions !== null && sessions?.length !== entry.sessions.length) ||
      (entry.shelfSessions !== undefined && shelfSessions?.length !== entry.shelfSessions.length) ||
      idRemoved

    if (changed) {
      // Remove stale row copies independently, but decrement `sessionCount` only when
      // the evicted member was still represented in `entry.sessionIds` (a non-paged
      // `applyBackendProjectTreeCounts` refresh can already have updated `sessionIds`
      // and `sessionCount` while retaining stale hydrated rows).
      const removedCount = idRemoved ? 1 : 0
      removed = true
      next[key] = {
        ...entry,
        ...(entry.shelfSessions !== undefined ? { shelfSessions } : {}),
        sessionCount: Math.max(0, entry.sessionCount - removedCount),
        sessionIds,
        sessions
      }
    }
  }

  if (removed) {
    $portalProjectSessions.set(next)
  }

  return removeSupplementalPortalRows(owner, sessionId, isProjectCurrent) || removed
}

/** The agents the Portal caches hold rows for, read off their cache keys (`agentSidebarKey`, plus
 *  `::<projectId>` on the per-project caches). */
function cachedPortalOwners(): AgentSidebarOwner[] {
  const ownerKeys = new Set<string>([
    ...Object.keys($portalNonExplicitShelfSessions.get()),
    ...Object.keys($portalNoProjectPreviewSessions.get()),
    ...Object.values($portalCarriedSessions.get()).map(entry => entry.agent)
  ])

  for (const key of [...Object.keys($portalProjectSessions.get()), ...Object.keys($portalLocalProjectSessions.get())]) {
    const end = key.indexOf(']::')

    if (end > 0) {
      ownerKeys.add(key.slice(0, end + 1))
    }
  }

  const owners: AgentSidebarOwner[] = []

  for (const key of ownerKeys) {
    const parsed: unknown = JSON.parse(key)

    if (Array.isArray(parsed) && typeof parsed[1] === 'string') {
      owners.push({ connectionId: typeof parsed[0] === 'string' ? parsed[0] : null, profile: parsed[1] })
    }
  }

  return owners
}

/** Drop chats the backend no longer lists from every agent's Portal caches. A delete or archive
 *  tombstone only HIDES their cached copies; once projects.tree prunes it, any copy still cached
 *  (a project page, a shelf, a preview) is back in the sidebar until the next refetch replaces it
 *  (HADESK-744). Tombstones are keyed by id alone, so this sweeps the same scope they hid. */
export function evictPortalSessionRowsEverywhere(sessionIds: readonly string[]): void {
  if (!sessionIds.length) {
    return
  }

  const owners = cachedPortalOwners()

  for (const sessionId of sessionIds) {
    for (const owner of owners) {
      removePortalProjectSessionRow(owner, sessionId)
    }
  }
}
