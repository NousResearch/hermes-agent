import type { SessionInfo } from '@/hermes'
import type { PortalProject } from '@/store/portal-projects'

import { kanbanWorktreeDir, type SidebarProjectTree, type SidebarSessionGroup } from '../projects/workspace-groups'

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

/** Whether a session's checkout sits in (or at) a lane folder. A kanban lane only claims real
 *  kanban task worktrees (`<repo>/.worktrees/t_<hex>`), so a user-named `.worktrees/<slug>` is
 *  never misclassified as `kanban`. */
function laneMatchesPath(lane: Lane, lanePath: string, sessionPath: string): boolean {
  if (lane.group.isKanban) {
    return kanbanWorktreeDir(sessionPath) === lanePath
  }

  return sessionPath === lanePath || sessionPath.startsWith(`${lanePath}/`)
}

/** A session's lane inside the tree: the exact snapshot lane when the row is paged in, else the
 *  longest lane folder containing its cwd (the live overlay can add rows faster than a tree
 *  refresh). Hydrated `projects.project_sessions` lanes shadow tree lanes in the portal store, but
 *  a `hydrate=false` tree still matches by path and recorded branch. */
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
  const branch = (session.git_branch || '').trim()
  let candidates: Lane[] = []
  let bestLength = -1

  if (sessionPath) {
    for (const lane of lanes) {
      const lanePath = normalizePath(lane.group.path)

      if (!lanePath || !laneMatchesPath(lane, lanePath, sessionPath)) {
        continue
      }

      if (lanePath.length > bestLength) {
        candidates = [lane]
        bestLength = lanePath.length
      } else if (lanePath.length === bestLength) {
        candidates.push(lane)
      }
    }
  }

  // Main-checkout branches share their repo root: the recorded branch, not lane order, decides.
  if (candidates.length > 1 && branch) {
    const matching = candidates.find(lane => lane.group.label === branch)

    if (matching) {
      return matching
    }
  }

  if (candidates.length > 0) {
    return candidates[0]
  }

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

  const lanes: Lane[] = node.repos
    .flatMap(repo => repo.groups.map(group => ({ group, id: group.id })))
    // A folder project's heuristic lanes are non-git: they have no branch to show, and they must
    // not become a second lane that fabricates a split beside a real repo.
    .filter(lane => lane.group.isGit !== false)

  if (lanes.length === 0) {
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
