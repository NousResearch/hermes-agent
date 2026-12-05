/** In-place single-row delta patchers and eviction/count reconciliation for
 *  `$projectTree` (HADESK-357), sibling to `portal-project-delta.ts`. */
import type { SidebarProjectTree } from '@/app/chat/sidebar/projects/workspace-groups'
import type { SessionInfo } from '@/hermes'
import {
  changeNoticeConnectionMatches,
  normalizeChangeProfile
} from '@/store/change-notice-keys'
import { updateProjectTreeForOwner } from '@/store/projects'
import { sessionMatchesStoredId } from '@/store/session'

const DEFAULT_PROJECT_PREVIEW_CAP = 5

function recencyOf(row: SessionInfo): number {
  return Number(row.last_active || row.started_at || 0)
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

/** Patch one updated session row across `owner`'s `$projectTree` preview, shelf,
 *  and hydrated repo lanes in place without triggering a `projects.tree` rebuild. */
export function patchProjectTreeSessionRow(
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

function removeSessionFromProjectNode(
  project: SidebarProjectTree,
  owner: { connectionId: null | string; profile: string },
  sessionId: string
): { ambiguous: boolean; project: SidebarProjectTree } {
  const removedInProject = new Set<string>()
  const previewSessions = project.previewSessions?.length
    ? stripMatchingRows(project.previewSessions, owner, sessionId, removedInProject)
    : project.previewSessions
  const shelfSessions = project.shelfSessions?.length
    ? stripMatchingRows(project.shelfSessions, owner, sessionId, removedInProject)
    : project.shelfSessions
  const strippedRepos = stripSessionFromProjectRepos(project.repos, owner, sessionId, removedInProject)
  const nextSessionIds =
    project.sessionIds?.length && projectNodeMatchesOwner(project, owner)
      ? project.sessionIds.filter(id => id !== sessionId)
      : project.sessionIds
  const idsChanged = nextSessionIds !== project.sessionIds && nextSessionIds?.length !== project.sessionIds?.length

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
  let ambiguous = false

  if (!strippedRepos.changed && projectRemovedCount > 0 && project.repos.length > 0) {
    const overview = reconcileUnhydratedOverviewCounts(project.repos, nextProjectCount, projectRemovedCount)
    nextRepos = overview.repos
    ambiguous = overview.ambiguous
  }

  return {
    ambiguous,
    project: {
      ...project,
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
