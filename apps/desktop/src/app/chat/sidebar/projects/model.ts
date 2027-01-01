import { useStore } from '@nanostores/react'
import { useEffect, useMemo, useRef, useState } from 'react'

import type { HermesGitWorktree } from '@/global'
import type { SessionInfo } from '@/hermes'
import { desktopGit, desktopGitFor } from '@/lib/desktop-git'
import { mapPool } from '@/lib/pool'
import { $sidebarWorkspaceNodeOpen, toggleWorkspaceNodeCollapsed } from '@/store/layout'
import { $worktreeRefreshToken } from '@/store/projects'

import { rankSessions } from '../order'

import { projectOwnerRoute } from './gateway-project-rows'
import { type SessionOwnerKey, sessionRecency, type SidebarProjectTree, uniqueConversations } from './workspace-groups'

// Page size when revealing more already-loaded rows within a workspace group.
export const SIDEBAR_GROUP_PAGE = 5

// Recent sessions previewed under each project in the overview.
export const PROJECT_PREVIEW_COUNT = 3

// Rows each "Show more" adds to a project's list (an overview row, an entered
// lane, entered Home). Large enough that 50+ sessions are a click or two away,
// small enough that a 5000-chat Home never mounts every row at once.
export const PROJECT_SESSION_PAGE = 50

/** The older pages of a list the gateway sends a page at a time. */
export interface RowPager {
  /** Names the next page; null once every row is loaded. */
  cursor: null | string
  loading: boolean
  loadOlder: () => void
}

export interface RevealedRows<T> {
  shown: T[]
  /** How many rows the next `showMore()` adds (0: none known). */
  more: number
  /** That step shows the last of them. */
  last: boolean
  /** Older rows exist, but the total does not say how many. */
  uncounted: boolean
  showMore: () => void
}

// Reveal `rows` a step at a time: the first `first`, then PROJECT_SESSION_PAGE
// per `showMore()`. With a `pager`, a step counts the rows still on the gateway
// (`total`) and loads the pages it needs, so a row that says "Show 50 more"
// shows 50 more (#174526).
export function useRevealedRows<T>(
  rows: T[],
  first: number,
  total = rows.length,
  pager?: RowPager
): RevealedRows<T> {
  const [asked, setAsked] = useState(0)
  const limit = Math.max(first, asked)
  const shown = rows.length > limit ? rows.slice(0, limit) : rows
  const cursor = pager?.cursor ?? null
  const left = (cursor ? Math.max(total, rows.length) : rows.length) - shown.length

  // A page can hold rows this list does not show (pins, filter misses, another
  // lane's), so a step keeps loading until it has its rows. Each page is asked
  // for once: a failed one waits for the next click.
  const loadedCursor = useRef<null | string>(null)

  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- remembers the page this effect asked for, mirrors no atom
  useEffect(() => {
    if (pager && cursor && !pager.loading && rows.length < Math.min(asked, total) && loadedCursor.current !== cursor) {
      loadedCursor.current = cursor
      pager.loadOlder()
    }
  }, [asked, cursor, pager, rows.length, total])

  return {
    shown,
    more: Math.min(PROJECT_SESSION_PAGE, left),
    last: left <= PROJECT_SESSION_PAGE,
    uncounted: Boolean(cursor) && left <= 0,
    showMore: () => {
      const next = shown.length + PROJECT_SESSION_PAGE

      setAsked(next)

      if (pager && cursor && !pager.loading && (left <= 0 || rows.length < Math.min(next, total))) {
        loadedCursor.current = cursor
        pager.loadOlder()
      }
    }
  }
}

// Max concurrent `git worktree list` probes when a project spans many repos.
const WORKTREE_PROBE_CONCURRENCY = 4

const pathListKey = (paths: string[]): string =>
  paths
    .map(path => path.trim())
    .filter(Boolean)
    .sort((a, b) => a.localeCompare(b))
    .join('\n')

// Every session in a project, across its repos/worktrees (order-agnostic).
const projectSessions = (project: SidebarProjectTree): SessionInfo[] =>
  project.repos.flatMap(repo => repo.groups.flatMap(group => group.sessions))

export const projectTreeCwd = (project: SidebarProjectTree): null | string =>
  project.path || project.repos.find(repo => repo.path)?.path || null

// Overview rows carry their activity stamp from the backend (lanes are empty in
// overview mode), falling back to loaded session times when present.
const projectActivityTime = (project: SidebarProjectTree): number =>
  Math.max(
    project.lastActive ?? 0,
    projectSessions(project).reduce((latest, s) => Math.max(latest, sessionRecency(s)), 0)
  )

// The project's most-recent sessions, for the overview preview under each row.
export const latestProjectSessions = (project: SidebarProjectTree, limit: number): SessionInfo[] =>
  [...projectSessions(project)].sort((a, b) => sessionRecency(b) - sessionRecency(a)).slice(0, limit)

// The overview payload carries only the most-recent preview rows per project.
// Once the user asks for the rest, the project's full lanes are fetched on
// demand. The live overlay wins on duplicates (a chat compressed since then has
// a new id), but can include rows older than some hydrated rows, so order the
// combined result, not just each half. Home lists several gateways' chats, which
// can share an id: `ownerKey` keeps those apart.
export const expandedProjectSessions = (
  preview: SessionInfo[],
  hydrated: SidebarProjectTree,
  rankIds: readonly string[],
  ownerKey?: SessionOwnerKey
): SessionInfo[] => {
  const rows = uniqueConversations([...preview, ...projectSessions(hydrated)], ownerKey)

  return rankSessions(
    rows.sort((a, b) => sessionRecency(b) - sessionRecency(a)),
    rankIds
  )
}

// Home is a fixture, not a project: it always leads the overview, above the
// active project and outside any hand-picked order.
const homeFirst = (projects: SidebarProjectTree[]): SidebarProjectTree[] =>
  projects[0]?.isNoProject || !projects.some(project => project.isNoProject)
    ? projects
    : [...projects.filter(project => project.isNoProject), ...projects.filter(project => !project.isNoProject)]

export function sortProjectsForOverview(
  projects: SidebarProjectTree[],
  activeProjectId: null | string
): SidebarProjectTree[] {
  const sorted = [...projects].sort((a, b) => {
    const aActive = Boolean(activeProjectId && a.id === activeProjectId && !a.isAuto)
    const bActive = Boolean(activeProjectId && b.id === activeProjectId && !b.isAuto)

    if (aActive !== bActive) {
      return aActive ? -1 : 1
    }

    if (!a.isAuto !== !b.isAuto) {
      return a.isAuto ? 1 : -1
    }

    const aHasSessions = a.sessionCount > 0
    const bHasSessions = b.sessionCount > 0

    if (aHasSessions !== bHasSessions) {
      return aHasSessions ? -1 : 1
    }

    return (
      projectActivityTime(b) - projectActivityTime(a) ||
      a.label.localeCompare(b.label, undefined, { sensitivity: 'base' })
    )
  })

  return homeFirst(sorted)
}

// Layer the user's manual drag-order over the deterministic sort.
//
// This can't just be `orderByIds`: that surfaces every id missing from the saved
// order at the TOP, which is right for sessions (a new chat should not sink) but
// wrong here. The overview also lists repos found by the disk scan that have
// zero Hermes sessions, and those arrive continuously — so once the user dragged
// anything, every freshly-scanned checkout jumped above the projects they
// actually work in.
//
// Fresh projects keep their place in the deterministic sort instead: ones with
// real activity go on top (a project you just started still surfaces), and
// zero-session discoveries sink below the hand-ordered list.
export function orderProjectsByIds(projects: SidebarProjectTree[], orderIds: string[]): SidebarProjectTree[] {
  if (!orderIds.length) {
    return projects
  }

  const byId = new Map(projects.map(project => [project.id, project]))
  const ordered = orderIds.map(id => byId.get(id)).filter((p): p is SidebarProjectTree => Boolean(p))
  const seen = new Set(ordered.map(project => project.id))
  const fresh = projects.filter(project => !seen.has(project.id))

  if (!fresh.length) {
    return homeFirst(ordered)
  }

  return homeFirst([
    ...fresh.filter(project => project.sessionCount > 0),
    ...ordered,
    ...fresh.filter(project => project.sessionCount <= 0)
  ])
}

// Project drill-in lanes are git-driven: source them from `git worktree list` so
// linked worktrees still appear even when their sessions aren't in the recents
// payload currently loaded in memory.
export function useRepoWorktreeMap(
  repoPaths: string[],
  enabled: boolean,
  /** The project the repos belong to: another gateway's are listed on that gateway. */
  project?: Pick<SidebarProjectTree, 'connectionId' | 'profile'>
): [Record<string, HermesGitWorktree[]>, boolean] {
  const [map, setMap] = useState<Record<string, HermesGitWorktree[]>>({})
  const [loading, setLoading] = useState(false)
  const key = useMemo(() => pathListKey(repoPaths), [repoPaths])
  // Refetch when a worktree is added/removed so a new lane shows immediately.
  const refreshToken = useStore($worktreeRefreshToken)
  const owner = project && projectOwnerRoute(project)
  const ownerConnection = owner?.connectionId
  const ownerProfile = owner?.profile

  useEffect(() => {
    const git =
      ownerConnection && ownerProfile
        ? desktopGitFor({ connectionId: ownerConnection, profile: ownerProfile })
        : desktopGit()

    if (!enabled || !repoPaths.length || !git?.worktreeList) {
      setMap({})
      setLoading(false)

      return
    }

    let cancelled = false

    setLoading(true)
    // Bounded so a many-repo project doesn't spawn a `git` process per repo at once.
    void mapPool(repoPaths, WORKTREE_PROBE_CONCURRENCY, async repoPath => {
      try {
        return [repoPath, await git.worktreeList(repoPath)] as const
      } catch {
        return [repoPath, []] as const
      }
    })
      .then(entries => void (cancelled || setMap(Object.fromEntries(entries))))
      .finally(() => void (cancelled || setLoading(false)))

    return () => {
      cancelled = true
    }
  }, [enabled, key, ownerConnection, ownerProfile, repoPaths, refreshToken])

  return [map, loading]
}

// Persisted open/collapse for a repo/worktree node. Lets a project's folder
// layout auto-restore when you enter it, and survive reloads.
//
// State is stored as the RESOLVED boolean per node (see `$sidebarWorkspaceNodeOpen`),
// so a node whose `defaultOpen` flips — an empty worktree/branch lane defaults
// collapsed, then defaults open once it holds a session — keeps whatever the
// user explicitly chose instead of having it silently reinterpreted. An absent
// id follows `defaultOpen`, so empty lanes still start collapsed until opened.
export function useWorkspaceNodeOpen(id: string, defaultOpen = true): [boolean, () => void] {
  const state = useStore($sidebarWorkspaceNodeOpen)

  return [state[id] ?? defaultOpen, () => toggleWorkspaceNodeCollapsed(id, defaultOpen)]
}
