import type { SessionInfo } from '@/hermes'
import type { PortalProject } from '@/store/portal-projects'

import type { SidebarProjectTree, SidebarSessionGroup } from '../projects/workspace-groups'

/** The branch lane a project chat belongs to, and the folder that lane checks out. */
export interface PortalWorktreeTag {
  /** The lane's branch (or worktree slug), as the backend tree labels it. */
  branchLabel: string
  /** The lane's checkout folder; `displayPath` shortens it for the tooltip. */
  worktreePath: string
}

export type PortalWorktreeTags = ReadonlyMap<string, PortalWorktreeTag>

const NO_TAGS: PortalWorktreeTags = new Map()

interface Lane {
  group: SidebarSessionGroup
  id: string
}

const normalizePath = (raw: null | string | undefined): string =>
  (raw ?? '').trim().replace(/\\/g, '/').replace(/\/+$/, '')

/** Every id a conversation has answered to across compression (HADESK-531). */
function conversationIds(session: SessionInfo): string[] {
  const ids = [session.id, session._lineage_root_id, ...(session._lineage_ids ?? [])]

  return ids.filter((id): id is string => Boolean(id))
}

/** The tree node for a Portal project: its backend id, with its folders as a fallback for
 *  folder-inferred projects whose tree id predates the projects.db row. */
function projectNodeFor(
  project: Pick<PortalProject, 'folders' | 'id' | 'path'>,
  tree: readonly SidebarProjectTree[]
): SidebarProjectTree | undefined {
  const byId = tree.find(node => node.id === project.id)

  if (byId) {
    return byId
  }

  const folders = new Set(
    [project.path, ...(project.folders ?? [])].map(normalizePath).filter((folder): folder is string => Boolean(folder))
  )

  if (folders.size === 0) {
    return undefined
  }

  return tree.find(node => {
    const nodePath = normalizePath(node.path)

    return Boolean(nodePath) && folders.has(nodePath)
  })
}

/** A session's lane inside the tree: the exact snapshot lane when the row is paged in, else the
 *  longest lane folder containing its cwd (the live overlay can add rows faster than a tree
 *  refresh). */
function laneForSession(
  session: SessionInfo,
  lanes: readonly Lane[],
  bySessionId: ReadonlyMap<string, Lane>
): Lane | undefined {
  for (const id of conversationIds(session)) {
    const lane = bySessionId.get(id)

    if (lane) {
      return lane
    }
  }

  const sessionPath = normalizePath(session.cwd || session.git_repo_root)

  if (!sessionPath) {
    return undefined
  }

  let best: Lane | undefined
  let bestLength = -1

  for (const lane of lanes) {
    const lanePath = normalizePath(lane.group.path)

    if (
      lanePath &&
      (sessionPath === lanePath || sessionPath.startsWith(`${lanePath}/`)) &&
      lanePath.length > bestLength
    ) {
      best = lane
      bestLength = lanePath.length
    }
  }

  if (best) {
    return best
  }

  const branch = (session.git_branch || '').trim()

  return branch ? lanes.find(lane => lane.group.label === branch) : undefined
}

/**
 * The worktree branch tags shown on a project's chat rows (HADESK-531, Figma 3175:10891).
 *
 * A tag appears only when every gate passes:
 *   1. Advanced interface mode — Simple never shows them.
 *   2. A git code project — a plain folder project (every lane `isGit: false`) never shows them.
 *   3. The project's chats span at least two distinct worktree lanes.
 *
 * Each session maps to its backend `projects.tree` lane. Kanban task worktrees share their single
 * synthetic lane tag (`isKanban`) instead of one tag per task branch.
 */
export function buildProjectWorktreeTags({
  advanced,
  project,
  sessions,
  tree
}: {
  advanced: boolean
  project: Pick<PortalProject, 'folders' | 'id' | 'path'>
  sessions: readonly SessionInfo[]
  tree: readonly SidebarProjectTree[]
}): PortalWorktreeTags {
  if (!advanced || sessions.length === 0) {
    return NO_TAGS
  }

  const node = projectNodeFor(project, tree)

  if (!node) {
    return NO_TAGS
  }

  const lanes: Lane[] = node.repos.flatMap(repo => repo.groups.map(group => ({ group, id: group.id })))

  // A folder project's one heuristic lane is marked non-git; it has no branch to show.
  if (!lanes.some(lane => lane.group.isGit !== false)) {
    return NO_TAGS
  }

  const bySessionId = new Map<string, Lane>()

  for (const lane of lanes) {
    for (const row of lane.group.sessions) {
      for (const id of conversationIds(row)) {
        bySessionId.set(id, lane)
      }
    }
  }

  const matched: { lane: Lane; session: SessionInfo }[] = []

  for (const session of sessions) {
    const lane = laneForSession(session, lanes, bySessionId)

    if (lane) {
      matched.push({ lane, session })
    }
  }

  // One location for every chat is not a worktree split: no tag anywhere.
  if (new Set(matched.map(entry => entry.lane.id)).size < 2) {
    return NO_TAGS
  }

  return new Map(
    matched.map(({ lane, session }) => [
      session.id,
      {
        branchLabel: lane.group.label,
        worktreePath:
          normalizePath(lane.group.path) || normalizePath(session.cwd) || normalizePath(session.git_repo_root)
      }
    ])
  )
}
