/** In-place single-row delta patchers for `$portalProjectSessions` (HADESK-357),
 *  kept out of `portal-projects.ts` so steady-state S5 deltas stay separate from
 *  project CRUD and paging state. */
import type { SessionInfo } from '@/hermes'
import { agentSidebarKey, type AgentSidebarOwner } from '@/store/agent-sidebar-preferences'
import {
  $portalNonExplicitShelfSessions,
  $portalProjectSessions,
  portalProjectCacheKey
} from '@/store/portal-projects'

/** Patch one updated session row across `owner`'s hydrated `$portalProjectSessions` lists
 *  in place for steady-state S5 deltas without refetching `projects.project_sessions`. */
export function patchPortalProjectSessionRow(
  owner: AgentSidebarOwner,
  updated: SessionInfo,
  isProjectCurrent?: (projectId: string) => boolean
): boolean {
  const prefix = portalProjectCacheKey(owner, '')
  const current = $portalProjectSessions.get()
  let patched = false
  const next = { ...current }

  for (const [key, entry] of Object.entries(current)) {
    if (!key.startsWith(prefix) || (!entry.sessions?.length && !entry.shelfSessions?.length)) {
      continue
    }

    if (isProjectCurrent && !isProjectCurrent(key.slice(prefix.length))) {
      continue
    }

    let entryChanged = false
    const sessions = entry.sessions?.length
      ? entry.sessions.map(row => {
          if (row.id !== updated.id && row._lineage_root_id !== updated.id) {
            return row
          }

          entryChanged = true
          patched = true

          return { ...row, ...updated }
        })
      : entry.sessions
    const shelfSessions = entry.shelfSessions?.length
      ? entry.shelfSessions.map(row => {
          if (row.id !== updated.id && row._lineage_root_id !== updated.id) {
            return row
          }

          entryChanged = true
          patched = true

          return { ...row, ...updated }
        })
      : entry.shelfSessions

    if (entryChanged) {
      next[key] = {
        ...entry,
        ...(shelfSessions !== entry.shelfSessions ? { shelfSessions } : {}),
        sessions
      }
    }
  }

  if (patched) {
    $portalProjectSessions.set(next)
  }

  const shelfOwnerKey = agentSidebarKey(owner)
  const nonExplicit = $portalNonExplicitShelfSessions.get()
  const ownerShelf = nonExplicit[shelfOwnerKey]

  if (ownerShelf?.length && (!isProjectCurrent || isProjectCurrent('__no_project__'))) {
    let shelfChanged = false
    const nextShelf = ownerShelf.map(row => {
      if (row.id !== updated.id && row._lineage_root_id !== updated.id) {
        return row
      }

      shelfChanged = true

      return { ...row, ...updated }
    })

    if (shelfChanged) {
      patched = true
      $portalNonExplicitShelfSessions.set({ ...nonExplicit, [shelfOwnerKey]: nextShelf })
    }
  }

  return patched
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

  const shelfOwnerKey = agentSidebarKey(owner)
  const nonExplicit = $portalNonExplicitShelfSessions.get()
  const ownerShelf = nonExplicit[shelfOwnerKey]

  if (ownerShelf?.length && (!isProjectCurrent || isProjectCurrent('__no_project__'))) {
    const nextShelf = ownerShelf.filter(row => row.id !== sessionId && row._lineage_root_id !== sessionId)

    if (nextShelf.length !== ownerShelf.length) {
      removed = true
      $portalNonExplicitShelfSessions.set({ ...nonExplicit, [shelfOwnerKey]: nextShelf })
    }
  }

  return removed
}
