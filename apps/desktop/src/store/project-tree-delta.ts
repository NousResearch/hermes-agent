/** In-place single-row delta patchers and eviction/count reconciliation for
 *  `$projectTree` (HADESK-357), sibling to `portal-project-delta.ts`. */
import type { SidebarProjectTree } from '@/app/chat/sidebar/projects/workspace-groups'
import type { SessionInfo } from '@/hermes'
import {
  changeNoticeConnectionMatches,
  normalizeChangeProfile
} from '@/store/change-notice-keys'
import { matchActiveFolderPortalProject } from '@/store/portal-project-folder-match'
import { updateProjectTreeForOwner } from '@/store/projects'
import { sessionMatchesStoredId } from '@/store/session'

const DEFAULT_PROJECT_PREVIEW_CAP = 5

function recencyOf(row: SessionInfo): number {
  return Number(row.last_active || row.started_at || 0)
}

function finiteNum(value: null | number | undefined): number {
  const parsed = Number(value || 0)

  return Number.isFinite(parsed) ? parsed : 0
}

function rowTokens(row: Pick<SessionInfo, 'input_tokens' | 'output_tokens'>): number {
  return finiteNum(row.input_tokens) + finiteNum(row.output_tokens)
}

function rowCostUsd(row: Pick<SessionInfo, 'actual_cost_usd' | 'estimated_cost_usd'>): number {
  const actual = finiteNum(row.actual_cost_usd)

  return actual || finiteNum(row.estimated_cost_usd)
}

function findCachedProjectRow(
  project: SidebarProjectTree,
  owner: { connectionId: null | string; profile: string },
  sessionId: string
): SessionInfo | undefined {
  const matches = (row: SessionInfo) => sessionMatchesStoredId(row, sessionId) && rowMatchesOwner(row, owner)
  const fromPreview = project.previewSessions?.find(matches)

  if (fromPreview) {
    return fromPreview
  }

  const fromShelf = project.shelfSessions?.find(matches)

  if (fromShelf) {
    return fromShelf
  }

  for (const repo of project.repos) {
    for (const group of repo.groups) {
      const hit = group.sessions.find(matches)

      if (hit) {
        return hit
      }
    }
  }

  return undefined
}

function hasFiniteTotals(project: SidebarProjectTree): boolean {
  return (
    (typeof project.totalTokens === 'number' && Number.isFinite(project.totalTokens)) ||
    (typeof project.totalCostUsd === 'number' && Number.isFinite(project.totalCostUsd))
  )
}

function applyProjectTotalsDelta(
  project: SidebarProjectTree,
  previousRow: SessionInfo | undefined,
  nextRow: SessionInfo | undefined,
  nextProjectCount?: number
): { totalCostUsd?: number; totalTokens?: number } {
  const out: { totalCostUsd?: number; totalTokens?: number } = {}
  const hasTokens = typeof project.totalTokens === 'number' && Number.isFinite(project.totalTokens)
  const hasCost = typeof project.totalCostUsd === 'number' && Number.isFinite(project.totalCostUsd)

  if (nextProjectCount === 0) {
    if (hasTokens) {
      out.totalTokens = 0
    }

    if (hasCost) {
      out.totalCostUsd = 0
    }

    return out
  }

  if (!previousRow) {
    return out
  }

  if (hasTokens) {
    const nextTokens = nextRow ? rowTokens(nextRow) : 0
    out.totalTokens = Math.max(0, project.totalTokens! + (nextTokens - rowTokens(previousRow)))
  }

  if (hasCost) {
    const nextCost = nextRow ? rowCostUsd(nextRow) : 0
    out.totalCostUsd = Math.max(
      0,
      Number((project.totalCostUsd! + (nextCost - rowCostUsd(previousRow))).toFixed(8))
    )
  }

  return out
}

function rowMatchesOwner(row: SessionInfo, owner: { connectionId: null | string; profile: string }): boolean {
  return (
    changeNoticeConnectionMatches(row.connection_id, owner.connectionId) &&
    normalizeChangeProfile(row.profile) === normalizeChangeProfile(owner.profile)
  )
}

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

function mergePatchedRow(existing: SessionInfo, updated: SessionInfo): SessionInfo {
  const merged: SessionInfo = {
    ...existing,
    ...updated,
    ...(updated.is_running !== undefined
      ? { is_running: Boolean(updated.is_running) }
      : updated.ended_at != null && existing.is_running
        ? { is_running: false }
        : {})
  }

  if (!updated.preview?.trim() && existing.preview?.trim()) {
    merged.preview = existing.preview
  }

  return merged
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
      ? base.map((row, idx) => (idx === existingIndex ? mergePatchedRow(row, updated) : row))
      : [...base, updated]
  merged.sort((a, b) => recencyOf(b) - recencyOf(a))

  // Cursor-backed paged projects use `previewSessions` as the page-1 backing buffer
  // before `nextCursor`: retain every loaded page-1 row on insertion so the former
  // tail row right before `nextCursor` is never dropped out of Show All / Load older.
  if (project.hasMore === true || Boolean(project.nextCursor)) {
    return merged
  }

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

function isProjectNodeTruncated(project: SidebarProjectTree): boolean {
  return Boolean(
    project.hasMore === true ||
      project.hasMore === null ||
      (Array.isArray(project.sessionIds) && project.sessionIds.length < project.sessionCount)
  )
}

function patchSessionList(
  list: SessionInfo[] | undefined,
  owner: { connectionId: null | string; profile: string },
  updated: SessionInfo
): { changed: boolean; list: SessionInfo[] | undefined; matched: boolean } {
  if (!list?.length) {
    return { changed: false, list, matched: false }
  }

  let matched = false
  const out = list.map(row => {
    if (!sessionMatchesStoredId(row, updated.id) || !rowMatchesOwner(row, owner)) {
      return row
    }

    matched = true

    return mergePatchedRow(row, updated)
  })

  return { changed: matched, list: matched ? out : list, matched }
}

function projectNodeClaim(
  project: SidebarProjectTree,
  ownerMatches: boolean,
  updated: SessionInfo
): { claimed: boolean; explicitClaim: boolean } {
  if (!ownerMatches) {
    return { claimed: false, explicitClaim: false }
  }

  const explicitClaim = Boolean(updated.project_id && project.id === updated.project_id)
  const sessionIdsClaim = Boolean(project.sessionIds?.some(id => sessionMatchesStoredId(updated, id)))

  return { claimed: explicitClaim || sessionIdsClaim, explicitClaim }
}

function nextProjectSessionIds(
  project: SidebarProjectTree,
  updated: SessionInfo,
  explicitClaim: boolean
): string[] | undefined {
  if (!explicitClaim || !Array.isArray(project.sessionIds)) {
    return project.sessionIds
  }

  if (project.sessionIds.some(id => sessionMatchesStoredId(updated, id))) {
    return project.sessionIds
  }

  return [...project.sessionIds, updated.id]
}

function buildPatchedProjectNode(
  project: SidebarProjectTree,
  fields: {
    lastActive: number | undefined
    previewSessions: SessionInfo[] | undefined
    repos: SidebarProjectTree['repos']
    sessionIds: string[] | undefined
    shelfSessions: SessionInfo[] | undefined
    totals: { totalCostUsd?: number; totalTokens?: number }
  }
): SidebarProjectTree {
  const next: SidebarProjectTree = { ...project, ...fields.totals, repos: fields.repos }

  if (fields.lastActive !== undefined) {
    next.lastActive = fields.lastActive
  }

  if (fields.previewSessions) {
    next.previewSessions = fields.previewSessions
  }

  if (fields.shelfSessions) {
    next.shelfSessions = fields.shelfSessions
  }

  if (fields.sessionIds) {
    next.sessionIds = fields.sessionIds
  }

  return next
}

function patchProjectTreeNode(
  project: SidebarProjectTree,
  owner: { connectionId: null | string; profile: string },
  updated: SessionInfo,
  bumpedLastActive: number
): { matched: boolean; needsRefresh: boolean; project: SidebarProjectTree; truncatedOwner: boolean } {
  const ownerMatches = projectNodeMatchesOwner(project, owner)
  const truncatedOwner = ownerMatches && isProjectNodeTruncated(project)
  const { claimed, explicitClaim } = projectNodeClaim(project, ownerMatches, updated)
  const previousRow = findCachedProjectRow(project, owner, updated.id)
  const previewSessions = upsertProjectPreviewRow(project, owner, updated, claimed)
  const shelf = patchSessionList(project.shelfSessions, owner, updated)
  const mapped = mapProjectRepos(project.repos, list => patchSessionList(list, owner, updated).list ?? list)
  const previewChanged = previewSessions !== project.previewSessions
  const matched = claimed || previewChanged || shelf.matched || mapped.changed
  const nextSessionIds = nextProjectSessionIds(project, updated, explicitClaim)
  const touched = previewChanged || shelf.changed || mapped.changed || claimed
  const needsRefresh = touched && !previousRow && hasFiniteTotals(project)
  const nextLastActive = bumpedLastActive && touched ? Math.max(project.lastActive ?? 0, bumpedLastActive) : project.lastActive
  const totals = touched ? applyProjectTotalsDelta(project, previousRow, updated) : {}
  const changed =
    previewChanged ||
    shelf.changed ||
    mapped.changed ||
    nextSessionIds !== project.sessionIds ||
    nextLastActive !== project.lastActive

  if (!changed) {
    return { matched, needsRefresh, project, truncatedOwner }
  }

  return {
    matched,
    needsRefresh,
    project: buildPatchedProjectNode(project, {
      lastActive: nextLastActive,
      previewSessions,
      repos: mapped.repos,
      sessionIds: nextSessionIds,
      shelfSessions: shelf.list,
      totals
    }),
    truncatedOwner
  }
}

function unmatchedRowMayBelongToTruncatedProject(
  ownerProjects: readonly SidebarProjectTree[],
  truncatedOwnerIds: ReadonlySet<string>,
  updated: SessionInfo
): boolean {
  if (!truncatedOwnerIds.size) {
    return false
  }

  // Explicit pin: refresh only if the target project is not yet present in the tree.
  if (updated.project_id) {
    return !ownerProjects.some(project => project.id === updated.project_id)
  }

  const hasTruncatedNoProject = () =>
    ownerProjects.some(project => project.isNoProject && truncatedOwnerIds.has(project.id))

  // Explicitly detached (`project_id === ''`): can only live in a truncated Home bucket.
  if (updated.project_id === '') {
    return hasTruncatedNoProject()
  }

  // Unpinned row: match `cwd` / `git_repo_root` against active folder-backed projects
  // (same deepest-segment matcher as `portal-project-delta.ts`).
  const folderCandidates = ownerProjects
    .filter(project => !project.isNoProject)
    .map(project => ({
      archived: project.archived,
      folders: project.folders ?? undefined,
      id: project.id,
      path: project.path
    }))
  const matchedFolderId = matchActiveFolderPortalProject(folderCandidates, [updated.cwd, updated.git_repo_root])

  if (matchedFolderId) {
    return truncatedOwnerIds.has(matchedFolderId)
  }

  return hasTruncatedNoProject()
}

/** Patch one updated session row across `owner`'s `$projectTree` preview, shelf,
 *  and hydrated repo lanes in place without triggering a `projects.tree` rebuild.
 *  When a paged/truncated owner project could own an unmatched row (or a claimed row has
 *  no cached baseline to delta-adjust finite project totals), signals `needsProjectTreeRefresh`. */
export function patchProjectTreeSessionRow(
  owner: { connectionId: null | string; profile: string },
  updated: SessionInfo
): { matched: boolean; needsProjectTreeRefresh: boolean } {
  const bumpedLastActive = recencyOf(updated)
  let matchedAny = false
  let needsTotalsRefresh = false
  const ownerProjects: SidebarProjectTree[] = []
  const truncatedOwnerIds = new Set<string>()

  updateProjectTreeForOwner(owner, current => {
    let changedAny = false
    const next = current.map(project => {
      if (projectNodeMatchesOwner(project, owner)) {
        ownerProjects.push(project)
      }

      const result = patchProjectTreeNode(project, owner, updated, bumpedLastActive)

      if (result.matched) {
        matchedAny = true
      }

      if (result.truncatedOwner) {
        truncatedOwnerIds.add(project.id)
      }

      if (result.needsRefresh) {
        needsTotalsRefresh = true
      }

      if (result.project !== project) {
        changedAny = true
      }

      return result.project
    })

    return changedAny ? next : current
  })

  return {
    matched: matchedAny,
    needsProjectTreeRefresh:
      needsTotalsRefresh || (!matchedAny && unmatchedRowMayBelongToTruncatedProject(ownerProjects, truncatedOwnerIds, updated))
  }
}

function reconcileUnhydratedOverviewCounts(
  repos: SidebarProjectTree['repos'],
  nextProjectCount: number,
  removedCount: number
): { ambiguous: boolean; changed: boolean; repos: SidebarProjectTree['repos'] } {
  if (nextProjectCount === 0) {
    let changed = false
    const cleared = repos.map(repo => {
      let groupsChanged = false
      const groups = repo.groups.map(group => {
        if (typeof group.sessionCount === 'number' && group.sessionCount > 0) {
          groupsChanged = true

          return { ...group, sessionCount: 0 }
        }

        return group
      })

      if (repo.sessionCount === 0 && !groupsChanged) {
        return repo
      }

      changed = true

      return { ...repo, groups: groupsChanged ? groups : repo.groups, sessionCount: 0 }
    })

    return { ambiguous: false, changed, repos: changed ? cleared : repos }
  }

  const nonEmptyRepoIndices: number[] = []

  for (let i = 0; i < repos.length; i += 1) {
    if (repos[i].sessionCount > 0) {
      nonEmptyRepoIndices.push(i)
    }
  }

  if (nonEmptyRepoIndices.length === 0) {
    return { ambiguous: false, changed: false, repos }
  }

  if (nonEmptyRepoIndices.length > 1) {
    return { ambiguous: true, changed: false, repos }
  }

  const targetIndex = nonEmptyRepoIndices[0]
  const targetRepo = repos[targetIndex]
  const nonEmptyGroupIndices: number[] = []

  for (let i = 0; i < targetRepo.groups.length; i += 1) {
    if ((targetRepo.groups[i].sessionCount ?? 0) > 0) {
      nonEmptyGroupIndices.push(i)
    }
  }

  const ambiguous = nonEmptyGroupIndices.length > 1
  const nextGroups =
    nonEmptyGroupIndices.length === 1
      ? targetRepo.groups.map((group, idx) =>
          idx === nonEmptyGroupIndices[0]
            ? { ...group, sessionCount: Math.max(0, (group.sessionCount ?? 0) - removedCount) }
            : group
        )
      : targetRepo.groups
  const nextRepos = repos.map((repo, idx) =>
    idx === targetIndex
      ? {
          ...repo,
          groups: nextGroups,
          sessionCount: Math.max(0, repo.sessionCount - removedCount)
        }
      : repo
  )

  return { ambiguous, changed: true, repos: nextRepos }
}

function stripMatchingRows(
  list: SessionInfo[],
  owner: { connectionId: null | string; profile: string },
  sessionId: string,
  evictedKeys: Set<string>
): SessionInfo[] {
  const kept = list.filter(row => {
    if (!(sessionMatchesStoredId(row, sessionId) && rowMatchesOwner(row, owner))) {
      return true
    }

    evictedKeys.add(row._lineage_root_id || row.id)

    return false
  })

  return kept.length === list.length ? list : kept
}

function stripSessionFromProjectRepos(
  repos: SidebarProjectTree['repos'],
  owner: { connectionId: null | string; profile: string },
  sessionId: string,
  removedInProject: Set<string>
): { changed: boolean; repos: SidebarProjectTree['repos'] } {
  let reposChanged = false
  const nextRepos = repos.map(repo => {
    const removedInRepo = new Set<string>()
    let repoChanged = false
    const groups = repo.groups.map(group => {
      const removedInGroup = new Set<string>()
      const sessions = stripMatchingRows(group.sessions, owner, sessionId, removedInGroup)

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

  return { changed: reposChanged, repos: reposChanged ? nextRepos : repos }
}

function filterProjectSessionIds(
  project: SidebarProjectTree,
  owner: { connectionId: null | string; profile: string },
  sessionId: string
): { idsChanged: boolean; nextSessionIds: string[] | undefined } {
  if (!project.sessionIds?.length || !projectNodeMatchesOwner(project, owner)) {
    return { idsChanged: false, nextSessionIds: project.sessionIds }
  }

  const nextSessionIds = project.sessionIds.filter(id => id !== sessionId)

  return { idsChanged: nextSessionIds.length !== project.sessionIds.length, nextSessionIds }
}

function removeSessionFromProjectNode(
  project: SidebarProjectTree,
  owner: { connectionId: null | string; profile: string },
  sessionId: string
): { ambiguous: boolean; project: SidebarProjectTree } {
  const previousRow = findCachedProjectRow(project, owner, sessionId)
  const removedInProject = new Set<string>()
  const previewSessions = project.previewSessions?.length
    ? stripMatchingRows(project.previewSessions, owner, sessionId, removedInProject)
    : project.previewSessions
  const shelfSessions = project.shelfSessions?.length
    ? stripMatchingRows(project.shelfSessions, owner, sessionId, removedInProject)
    : project.shelfSessions
  const strippedRepos = stripSessionFromProjectRepos(project.repos, owner, sessionId, removedInProject)
  const { idsChanged, nextSessionIds } = filterProjectSessionIds(project, owner, sessionId)

  if (
    previewSessions === project.previewSessions &&
    shelfSessions === project.shelfSessions &&
    !strippedRepos.changed &&
    !idsChanged
  ) {
    return { ambiguous: false, project }
  }

  const projectRemovedCount = removedInProject.size > 0 ? removedInProject.size : idsChanged ? 1 : 0
  const nextProjectCount = Math.max(0, project.sessionCount - projectRemovedCount)
  let nextRepos = strippedRepos.repos
  let ambiguous = !previousRow && nextProjectCount > 0 && hasFiniteTotals(project)

  if (!strippedRepos.changed && projectRemovedCount > 0 && project.repos.length > 0) {
    const overview = reconcileUnhydratedOverviewCounts(project.repos, nextProjectCount, projectRemovedCount)
    nextRepos = overview.repos
    ambiguous ||= overview.ambiguous
  }

  const totals = applyProjectTotalsDelta(project, previousRow, undefined, nextProjectCount)

  return {
    ambiguous,
    project: {
      ...project,
      ...totals,
      ...(previewSessions ? { previewSessions } : {}),
      ...(shelfSessions ? { shelfSessions } : {}),
      ...(idsChanged && nextSessionIds ? { sessionIds: nextSessionIds } : {}),
      repos: nextRepos,
      sessionCount: nextProjectCount
    }
  }
}

/** Evict one deleted or re-sourced session from `owner`'s `$projectTree` and keep
 *  project/repo/lane counts aligned. Reports `ambiguous: true` when an unhydrated
 *  paged overview has multiple non-empty lanes so the caller can refresh `projects.tree`. */
export function removeProjectTreeSessionRow(
  owner: { connectionId: null | string; profile: string },
  sessionId: string
): { ambiguous: boolean; removed: boolean } {
  let ambiguous = false
  const removed = updateProjectTreeForOwner(owner, current => {
    let changedAny = false
    const next = current.map(project => {
      const updated = removeSessionFromProjectNode(project, owner, sessionId)

      if (updated.ambiguous) {
        ambiguous = true
      }

      if (updated.project !== project) {
        changedAny = true
      }

      return updated.project
    })

    return changedAny ? next : current
  })

  return { ambiguous, removed }
}
