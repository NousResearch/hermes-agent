/** In-place single-row delta patchers for `$portalProjectSessions` (HADESK-357),
 *  kept out of `portal-projects.ts` so steady-state S5 deltas stay separate from
 *  project CRUD and paging state. */
import type { SessionInfo } from '@/hermes'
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

function comparisonSegments(rawPath: null | string | undefined): string[] {
  const trimmed = (rawPath ?? '').trim().replace(/[/\\]+$/, '')

  if (!trimmed) {
    return []
  }

  const segs = trimmed
    .split(/[/\\]/)
    .filter(Boolean)
    .map(segment => segment.normalize('NFC'))
  const isWindows = /^[A-Za-z]:[/\\]/.test(trimmed) || trimmed.startsWith('\\') || trimmed.startsWith('//')

  return isWindows ? segs.map(segment => segment.toLowerCase()) : segs
}

function segmentsUnder(folderSegs: readonly string[], targetSegs: readonly string[]): boolean {
  if (!folderSegs.length || targetSegs.length < folderSegs.length) {
    return false
  }

  return folderSegs.every((segment, index) => targetSegs[index] === segment)
}

function bestFolderMatchForTarget(
  projects: readonly PortalProject[],
  targetSegs: readonly string[]
): { depth: number; projectId: null | string } {
  let projectId: null | string = null
  let depth = -1

  for (const project of projects) {
    if (project.archived) {
      continue
    }

    const roots = project.folders?.length ? project.folders : project.path ? [project.path] : []

    for (const root of roots) {
      const rootSegs = comparisonSegments(root)

      if (rootSegs.length > depth && segmentsUnder(rootSegs, targetSegs)) {
        projectId = project.id
        depth = rootSegs.length
      }
    }
  }

  return { depth, projectId }
}

/** Resolve the single active folder owner across ordered targets (`[cwd, git_repo_root]`)
 *  using NFC-normalized path-segment depth with ties keeping the earlier target (`cwd`),
 *  matching `tui_gateway/project_tree.py:_FolderIndex` and `_project_for_session`. */
function matchActiveFolderOwner(
  projects: readonly PortalProject[],
  targets: readonly (null | string | undefined)[]
): null | string {
  let bestId: null | string = null
  let bestDepth = -1

  for (const target of targets) {
    const targetSegs = comparisonSegments(target)

    if (!targetSegs.length) {
      continue
    }

    const hit = bestFolderMatchForTarget(projects, targetSegs)

    if (hit.projectId && hit.depth > bestDepth) {
      bestId = hit.projectId
      bestDepth = hit.depth
    }
  }

  return bestId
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

  if (
    updated.project_id === '' ||
    (!Object.hasOwn(updated, 'project_id') && agentProjects.sessionProject[updated.id] === '')
  ) {
    return []
  }

  const explicitOwner = resolvePortalProjectForSession(agentProjects, { ...updated, cwd: null })
  const resolvedOwner =
    explicitOwner ?? matchActiveFolderOwner(agentProjects.projects, [updated.cwd, updated.git_repo_root])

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
