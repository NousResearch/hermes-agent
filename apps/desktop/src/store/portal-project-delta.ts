/** In-place single-row delta patchers for `$portalProjectSessions` (HADESK-357),
 *  kept out of `portal-projects.ts` so steady-state S5 deltas stay separate from
 *  project CRUD and paging state. */
import type { SessionInfo } from '@/hermes'
import type { AgentSidebarOwner } from '@/store/agent-sidebar-preferences'
import { $portalProjectSessions, portalProjectCacheKey } from '@/store/portal-projects'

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
    if (!key.startsWith(prefix) || !entry.sessions?.length) {
      continue
    }

    if (isProjectCurrent && !isProjectCurrent(key.slice(prefix.length))) {
      continue
    }

    let entryChanged = false
    const sessions = entry.sessions.map(row => {
      if (row.id !== updated.id && row._lineage_root_id !== updated.id) {
        return row
      }

      entryChanged = true
      patched = true

      return { ...row, ...updated }
    })

    if (entryChanged) {
      next[key] = { ...entry, sessions }
    }
  }

  if (patched) {
    $portalProjectSessions.set(next)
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

    const sessions = entry.sessions
      ? entry.sessions.filter(row => row.id !== sessionId && row._lineage_root_id !== sessionId)
      : entry.sessions
    const sessionIds = entry.sessionIds.filter(id => id !== sessionId)
    const changed =
      (entry.sessions !== null && sessions?.length !== entry.sessions.length) ||
      sessionIds.length !== entry.sessionIds.length

    if (changed) {
      removed = true
      next[key] = {
        ...entry,
        sessionCount: Math.max(0, entry.sessionCount - (entry.sessionIds.length - sessionIds.length)),
        sessionIds,
        sessions
      }
    }
  }

  if (removed) {
    $portalProjectSessions.set(next)
  }

  return removed
}
