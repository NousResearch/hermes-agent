/** In-place single-row delta patchers for `$portalProjectSessions` (HADESK-357),
 *  kept out of `portal-projects.ts` so steady-state S5 deltas stay separate from
 *  project CRUD and paging state. */
import type { SessionInfo } from '@/hermes'
import { cleanPath, isUnderPath } from '@/lib/path-compare'
import { agentSidebarKey, type AgentSidebarOwner } from '@/store/agent-sidebar-preferences'
import {
  $portalAgentProjects,
  $portalNonExplicitShelfSessions,
  $portalProjectSessions,
  type PortalProject,
  type PortalProjectBackendSessions,
  portalProjectCacheKey,
  resolvePortalProjectForSession
} from '@/store/portal-projects'

function recencyOf(row: SessionInfo): number {
  return Number(row.last_active || row.started_at || 0)
}

function isPortalEntryTruncated(entry: PortalProjectBackendSessions): boolean {
  return Boolean(
    entry.hasMore === true || entry.hasMore === null || entry.sessionIds.length < entry.sessionCount
  )
}

function matchedFolderDepth(project: PortalProject | undefined, target: null | string | undefined): number {
  const trimmed = target?.trim()

  if (!project || !trimmed) {
    return -1
  }

  const roots = project.folders?.length ? project.folders : project.path ? [project.path] : []
  let best = -1

  for (const root of roots) {
    if (root && isUnderPath(root, trimmed)) {
      const length = cleanPath(root).length

      if (length > best) {
        best = length
      }
    }
  }

  return best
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
  const hasDirectoryAnchor = Boolean(updated.cwd?.trim() || updated.git_repo_root?.trim())

  if (!agentProjects?.projects.length) {
    return updated.project_id == null && hasDirectoryAnchor ? [...truncatedProjectIds] : []
  }

  const projectById = new Map(agentProjects.projects.map(project => [project.id, project]))
  const byCwd = resolvePortalProjectForSession(agentProjects, updated)
  const repoRoot = updated.git_repo_root?.trim()
  const byRepo =
    repoRoot && repoRoot !== updated.cwd?.trim()
      ? resolvePortalProjectForSession(agentProjects, { ...updated, cwd: repoRoot })
      : null

  let resolvedOwner = byCwd ?? byRepo

  if (byCwd && byRepo && byCwd !== byRepo) {
    // Parity with backend `_project_for_session`: longest folder prefix wins; ties keep `cwd`.
    const cwdDepth = matchedFolderDepth(projectById.get(byCwd), updated.cwd)
    const repoDepth = matchedFolderDepth(projectById.get(byRepo), repoRoot)
    resolvedOwner = repoDepth > cwdDepth ? byRepo : byCwd
  }

  return truncatedProjectIds.filter(projectId => {
    if (projectById.has(projectId)) {
      return resolvedOwner === projectId
    }

    return updated.project_id == null && hasDirectoryAnchor
  })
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
