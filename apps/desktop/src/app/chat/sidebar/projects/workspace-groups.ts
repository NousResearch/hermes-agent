import type { HermesGitBranch, HermesGitWorktree } from '@/global'
import type { ProjectInfo, SessionInfo } from '@/hermes'
import { normalize } from '@/lib/text'

import { rankSessions } from '../order'

// Session grouping is now computed authoritatively on the backend
// (`tui_gateway/project_tree.py`, exposed via `projects.tree` /
// `projects.project_sessions`). The desktop is a thin renderer: this module
// only holds the render contract (the three tree interfaces) plus a couple of
// pure helpers and the VISUAL-ONLY worktree enhancer that injects empty lanes
// from `git worktree list`. It never decides session membership.

export interface SidebarSessionGroup {
  id: string
  label: string
  path: null | string
  sessions: SessionInfo[]
  // Profile color for the ALL-profiles view; absent for workspace groups.
  color?: null | string
  // True when this group is a repo's main checkout (vs a linked worktree).
  isMain?: boolean
  // True for the repo's primary ("home") checkout lane — the single lane that
  // collapses all main-checkout sessions, labeled by the worktree's LIVE branch
  // (defaulting to `main`). Renders a home glyph and pins to the top.
  isHome?: boolean
  // True for the synthetic lane that collapses all of a repo's kanban task
  // worktrees (`<repo>/.worktrees/t_*`) into one row, so a heavy board doesn't
  // spray hundreds of throwaway branch lanes across the sidebar.
  isKanban?: boolean
  // False ONLY for the non-git heuristic lane of a plain folder (backend
  // `_place_by_heuristic`): it renders like a main lane but `git switch` on it
  // dies with "fatal: not a git repository", so branch-targeted actions must
  // skip it (#61362). Absent (undefined) on lanes from older backends — treat
  // missing as git, matching the historical behavior.
  isGit?: boolean
  mode?: 'profile' | 'source' | 'workspace'
  sourceId?: string
  // Exact owner for gateway/profile sidebar sections; absent for workspace lanes.
  connectionId?: null | string
  profile?: string
  /** Exact total sessions in this lane across all pages (emitted in paged responses). */
  sessionCount?: number
}

/** A repo node: holds its branch/worktree lanes (`repo -> lane -> sessions`). */
export interface SidebarWorkspaceTree {
  id: string
  label: string
  path: null | string
  groups: SidebarSessionGroup[]
  sessionCount: number
}

/** A project node: human-named (or repo-derived), holds its repo subtree. */
export interface SidebarProjectTree {
  id: string
  label: string
  path: null | string
  color?: null | string
  icon?: null | string
  archived?: boolean
  // A git repo root promoted automatically (not a user-created projects.db row).
  // Deletable = dismissable.
  isAuto?: boolean
  // The synthetic bucket (labeled "Home") holding every session no project
  // claimed. It has no folder, so no repo/worktree structure — its one lane
  // exists only to carry the rows.
  isNoProject?: boolean
  // An auto project whose folder belongs to an archived project: its chats stay reachable, but
  // project pickers leave it out. Absent from older backends.
  inArchivedProject?: boolean | null
  // Folders of its chats, as written, that only their own machine can place: reached through a
  // symlink, or in no project (Home). Sent while a project is archived.
  linkedCwds?: null | string[]
  // An explicit project's declared folder paths. Absent on auto/Home nodes and from older backends.
  folders?: null | string[]
  // Set only on a project that exists on another gateway (`withGatewayProjectRows`), with the
  // profile there that a new session in it starts on.
  connectionId?: string
  profile?: string
  repos: SidebarWorkspaceTree[]
  sessionCount: number
  // Tokens and spend over the same sessions `sessionCount` counts, summed by
  // the backend — the tree only carries a preview of the rows themselves.
  totalTokens?: number
  // Max activity timestamp across the project's sessions (overview sort key).
  lastActive?: number
  // Up to N most-recent sessions for the overview preview (set by `projects.tree`).
  previewSessions?: SessionInfo[]
  // Every session id the backend assigned to this project — the authoritative
  // owner set the live overlay keys on (complete, unlike `previewSessions`).
  sessionIds?: string[]
  /** True iff older sessions remain on the backend after the loaded page(s). */
  hasMore?: boolean
  /** Opaque cursor pointing after the last session of the latest loaded page. */
  nextCursor?: null | string
  /** Project-wide `(last_active, id)` tail of the latest loaded page, captured before shelf/filter/live overlays. */
  pageTail?: ProjectPageTail | null
  /** Pinned or currently running sessions belonging to this project that fell outside page 1. */
  shelfSessions?: SessionInfo[]
}

export interface ProjectPageTail {
  id: string
  ts: number
}

/** Path split into segments, ignoring trailing slashes and mixed separators. */
const segments = (path: string): string[] =>
  path
    .replace(/[/\\]+$/, '')
    .split(/[/\\]/)
    .filter(Boolean)

// Windows spellings: drive-letter (`C:\…`), UNC (`\\srv`, `//srv`), or any
// backslash-rooted path (`\wsl.localhost\…`). A single leading `/` stays POSIX.
// Mirrors the backend `_is_windows_path` so the live overlay places rows into
// the same project the backend tree would.
const isWindowsPath = (path: string): boolean =>
  /^[A-Za-z]:[/\\]/.test(path) || path.startsWith('\\') || path.startsWith('//')

/**
 * Segments for identity comparison: Windows paths fold case (and separators, via
 * {@link segments}) so `C:\Work` and `c:/work` are one lane; POSIX stays
 * case-sensitive. Comparison-only — emitted ids/labels keep their spelling.
 *
 * Segments are NFC-normalized before comparing: the same on-disk folder can
 * reach us as NFC (typed paths, backend cwd) or NFD (macOS file pickers,
 * HFS+/APFS round-trips), and case folding does not unify the two forms — an
 * accented project folder would otherwise render empty (#65014). Mirrors
 * `_comparison_segments` in `tui_gateway/project_tree.py`.
 */
const isShare = (path?: null | string) => {
  if (!path || !/^[/\\]{2}/.test(path)) {
    return false
  }

  // Device prefixes also name local drives. Only their UNC namespace is a share.
  return !/^[\\/]{2}[?.][/\\]/.test(path) || /^[/\\]{2}[?.][/\\]UNC[/\\]/i.test(path)
}

const comparisonSegments = (path: string, checkout = false): string[] => {
  const comparable = path.replace(/^[/\\]{2}[?.][/\\]unc[/\\]/i, '//')
  const parts = segments(comparable).map(seg => seg.normalize('NFC'))

  if (!isWindowsPath(path)) {
    return parts
  }

  const share = isShare(path)

  if (share && parts[0]?.toLowerCase() === 'wsl$') {
    parts[0] = 'wsl.localhost'
  }

  // Windows server/share names ignore case. Folders on the share may not.
  return parts.map((part, i) => (checkout && share && i >= 2 ? part : part.toLowerCase()))
}

const pathKey = (path: null | string | undefined): string => comparisonSegments(path ?? '').join('/')

export const checkoutKey = (path: null | string | undefined): string => comparisonSegments(path ?? '', true).join('/')

// Keep path operations separate from stable project and worktree identifiers.
const shareId = (path: string): string => (isShare(path) ? '//' + checkoutKey(path) : path)
const checkoutId = (root: string, path: string) =>
  isShare(path) ? shareId(root) + '::checkout::' + shareId(path) : path

/** Segment depth of a path, counted like {@link isPathUnder} compares it. */
export const pathDepth = (path: null | string | undefined): number => comparisonSegments(path ?? '').length

/** Last path segment. */
export const baseName = (path: string): string | undefined => segments(path).pop()

// The `.worktrees` dir for a KANBAN-TASK worktree path, else null. Only matches
// task worktrees (`<repo>/.worktrees/t_<hex>`, the `t_…` id kanban_db mints) so
// the many ephemeral task worktrees collapse into one lane — while user-named
// "New worktree" dirs (`<repo>/.worktrees/<slug>`) stay as their own lanes.
const KANBAN_DIR_RE = /^(.*[/\\]\.worktrees)[/\\]t_[0-9a-f]+[/\\]?$/

export function kanbanWorktreeDir(path: string): null | string {
  return path.match(KANBAN_DIR_RE)?.[1] ?? null
}

/** Label for a main-checkout lane whose session recorded no branch. */
export const DEFAULT_BRANCH_LABEL = 'main'

/**
 * The branch "+" on a lane should `git switch` to before opening a session, or
 * null to open on whatever the checkout is on now. A main-checkout lane label
 * is a display value: a row with no recorded `git_branch` falls back to
 * DEFAULT_BRANCH_LABEL (backend and live overlay alike). `git switch main` then
 * dies with "invalid reference: main" on a `master` repo (#108694). Only a
 * label that git lists as a branch (local, or a remote-tracking ref
 * `git switch` can DWIM) counts as a switch target.
 */
export function laneSwitchTarget(
  group: Pick<SidebarSessionGroup, 'isGit' | 'isMain' | 'label' | 'path'>,
  branches: readonly Pick<HermesGitBranch, 'isRemote' | 'name'>[]
): null | string {
  const label = group.label.trim()

  if (!group.isMain || group.isGit === false || !group.path || !label) {
    return null
  }

  const known = branches.some(branch =>
    branch.isRemote ? branch.name.slice(branch.name.indexOf('/') + 1) === label : branch.name === label
  )

  return known ? label : null
}

/** Id of the Home bucket (must match the backend tree's `NO_PROJECT_ID`). */
export const NO_PROJECT_ID = '__no_project__'

/**
 * A session with nowhere to be placed: no cwd and no recorded repo root. These
 * are the rows the Home bucket owns on sight — a row WITH a cwd that the
 * backend couldn't place (junk root, deleted workspace) needs the backend's
 * probes, so Home takes it only once the snapshot's owner map files it there.
 */
export const isDetachedSession = (session: SessionInfo): boolean =>
  !(session.cwd || '').trim() && !(session.git_repo_root || '').trim()

/** The one definition of a main-checkout lane id (must match the backend tree). */
export const branchLaneId = (repoRoot: string, branch?: string): string =>
  `${shareId(repoRoot)}::branch::${(branch ?? '').trim()}`

/** A session's recency stamp (last activity, falling back to creation). */
export const sessionRecency = (session: SessionInfo): number => session.last_active || session.started_at || 0

/** Default-branch names that pin to the top and read as the repo's trunk. */
const TRUNK_BRANCHES = new Set(['main', 'master', 'trunk', 'develop'])

const isTrunkLane = (group: SidebarSessionGroup): boolean =>
  Boolean(group.isMain) && TRUNK_BRANCHES.has(group.label.toLowerCase())

/** A lane's recency = its most-recently-active session (empty lanes sink). */
const laneActivity = (group: SidebarSessionGroup): number =>
  group.sessions.reduce((max, session) => Math.max(max, sessionRecency(session)), 0)

// Lane tiers (low sorts first): the repo's primary ("home") checkout pins above
// everything (it's "where you are", labeled by its live branch), then trunk,
// then ordinary branches/worktrees, then the kanban aggregate.
const laneRank = (group: SidebarSessionGroup): number =>
  group.isHome ? 0 : isTrunkLane(group) ? 1 : group.isKanban ? 3 : 2

/**
 * Sort by tier (home → trunk → branches/worktrees → kanban); within a tier, by
 * most-recent activity (empty lanes fall last), label as the tiebreak.
 */
function compareWorktreeGroups(a: SidebarSessionGroup, b: SidebarSessionGroup): number {
  const byRank = laneRank(a) - laneRank(b)

  if (byRank !== 0) {
    return byRank
  }

  const byActivity = laneActivity(b) - laneActivity(a)

  return byActivity || a.label.localeCompare(b.label, undefined, { sensitivity: 'base' })
}

export function sortWorktreeGroups(groups: SidebarSessionGroup[]): SidebarSessionGroup[] {
  return [...groups].sort(compareWorktreeGroups)
}

function liveWorktreeIndex(discoveredWorktrees: HermesGitWorktree[]) {
  // Branch-primary labels: a linked worktree's identity in every git UI (VS
  // Code, JetBrains, lazygit, …) is its CHECKED-OUT BRANCH, not the directory it
  // happens to live in. The backend labels these lanes by dir/slug; relabel them
  // to the live branch from `git worktree list` so the sidebar matches the
  // composer's branch strip. Detached worktrees (no branch) keep their dir label.
  const liveBranchByPath = new Map<string, string>()
  // Inverse: branch → its ONE live worktree path. git guarantees a branch is
  // checked out in at most one worktree, so this mapping is a function and can
  // re-anchor a lane whose stored path has drifted from git truth.
  const livePathByBranch = new Map<string, string>()

  for (const worktree of discoveredWorktrees) {
    const wtPath = checkoutKey(worktree.path)
    const branch = worktree.branch?.trim()

    if (wtPath && branch && !worktree.detached) {
      liveBranchByPath.set(wtPath, branch)
      livePathByBranch.set(branch.toLowerCase(), worktree.path.trim())
    }
  }

  // The primary ("home") checkout's LIVE branch. A repo dir is only ever on ONE
  // branch, so every main-checkout session lane (historical branches over the
  // same root path) collapses into a single home lane labeled by this live
  // branch, defaulting to `main`. Known only when the local git probe ran;
  // remote backends keep the backend's recorded-branch main lane untouched.
  const mainWorktree = discoveredWorktrees.find(w => w.isMain)
  const homeBranch = mainWorktree && !mainWorktree.detached ? mainWorktree.branch?.trim() || DEFAULT_BRANCH_LABEL : ''

  return { liveBranchByPath, livePathByBranch, homeBranch }
}

/**
 * VISUAL enhancer only: inject empty lanes from a live `git worktree list` so a
 * repo shows its branches/worktrees even when they have no Hermes sessions yet.
 * The repo's real session lanes already come fully built from the backend
 * (`projects.project_sessions`); this never adds or moves session rows, and it
 * degrades to a no-op on remote backends (where the Electron probe returns
 * nothing). Lanes already present (by id/path) are left untouched.
 */
export function mergeRepoWorktreeGroups(
  repo: Pick<SidebarWorkspaceTree, 'groups' | 'id' | 'path'>,
  discoveredWorktrees?: HermesGitWorktree[]
): SidebarSessionGroup[] {
  const { liveBranchByPath, livePathByBranch, homeBranch } = liveWorktreeIndex(discoveredWorktrees ?? [])

  // Reconcile a LINKED worktree lane against git truth so its label AND path
  // describe the SAME worktree. Two repair directions:
  //  1. Path git knows → relabel to that path's live branch (git UIs identify a
  //     worktree by its checked-out branch, not the dir it lives in).
  //  2. Path git DOESN'T know but the label IS a live branch → the lane's path
  //     has gone stale; re-anchor it to that branch's real path, else "reveal"
  //     opens a different, stale checkout. The home checkout is folded
  //     separately (below), never here.
  const reconcile = (group: SidebarSessionGroup): SidebarSessionGroup => {
    if (group.isMain || group.isKanban) {
      return group
    }

    const branchForPath = liveBranchByPath.get(checkoutKey(group.path))

    if (branchForPath) {
      return branchForPath !== group.label ? { ...group, label: branchForPath } : group
    }

    // A saved share folder can be offline. A matching branch name elsewhere is
    // not evidence that this checkout moved, especially for older chats.
    if (group.isGit === false || isShare(group.path)) {
      return group
    }

    const livePath = livePathByBranch.get(normalize(group.label))

    if (livePath && checkoutKey(livePath) !== checkoutKey(group.path)) {
      return { ...group, id: livePath, path: livePath }
    }

    return group
  }

  const dedupeById = (sessions: SessionInfo[]): SessionInfo[] => {
    const byId = new Map<string, SessionInfo>()

    for (const session of sessions) {
      byId.set(session.id, byId.get(session.id) ?? session)
    }

    return [...byId.values()]
  }

  // Fold every main-checkout lane into one home lane labeled by the live branch
  // (the root dir is only ever on one branch); reconcile the linked worktrees.
  // Always shown, even with no sessions on the current branch yet. Remote
  // backends (no probe → no homeBranch) keep their main lanes untouched.
  const mainGroups = repo.groups.filter(group => group.isMain)
  const reconciled = repo.groups.filter(group => !group.isMain).map(reconcile)

  if (homeBranch) {
    reconciled.push({
      id: branchLaneId(repo.id, homeBranch),
      label: homeBranch,
      path: repo.path,
      isMain: true,
      isHome: true,
      sessions: dedupeById(mainGroups.flatMap(group => group.sessions))
    })
  } else {
    reconciled.push(...mainGroups)
  }

  // Collapse any duplicate a re-anchor produced (a stale lane re-pointed onto a
  // path a real lane already holds) — keep the richer (more sessions) lane.
  const byPath = new Map<string, SidebarSessionGroup>()
  const merged: SidebarSessionGroup[] = []

  for (const group of reconciled) {
    const key = !group.isMain && group.path ? checkoutKey(group.path) : ''
    const existing = key ? byPath.get(key) : undefined

    if (existing) {
      if (group.sessions.length > existing.sessions.length) {
        merged[merged.indexOf(existing)] = group
        byPath.set(key, group)
      }

      continue
    }

    if (key) {
      byPath.set(key, group)
    }

    merged.push(group)
  }

  const seenIds = new Set(merged.map(group => group.id))
  const seenPaths = new Set(merged.map(group => checkoutKey(group.path)).filter(Boolean))
  // Dedupe by branch label too: a branch shows once even if it's checked out in
  // a linked worktree AND already has a session lane.
  const seenLabels = new Set(
    merged
      .filter(
        group =>
          group.isGit !== false &&
          (group.isMain || !isShare(group.path) || liveBranchByPath.has(checkoutKey(group.path)))
      )
      .map(group => group.label.toLowerCase())
  )

  for (const worktree of discoveredWorktrees ?? []) {
    const wtPath = worktree.path?.trim()

    if (!wtPath) {
      continue
    }

    // The home checkout is already the collapsed home lane (above).
    if (worktree.isMain && homeBranch) {
      continue
    }

    // Kanban task worktrees never get their own lane — they fold into the
    // session-derived `::kanban` bucket. Listing every `git worktree list` entry
    // here is exactly what blew the sidebar up to hundreds of empty rows.
    if (!worktree.isMain && kanbanWorktreeDir(wtPath)) {
      continue
    }

    const label =
      (worktree.isMain ? worktree.branch?.trim() || DEFAULT_BRANCH_LABEL : worktree.branch?.trim()) ||
      baseName(wtPath) ||
      wtPath

    const id = worktree.isMain ? branchLaneId(repo.id, label) : checkoutId(repo.path ?? repo.id, wtPath)

    const alreadySeen =
      seenIds.has(id) || seenLabels.has(label.toLowerCase()) || (!worktree.isMain && seenPaths.has(checkoutKey(wtPath)))

    if (alreadySeen) {
      continue
    }

    merged.push({ id, isMain: worktree.isMain, label, path: wtPath, sessions: [] })
    seenIds.add(id)
    seenPaths.add(checkoutKey(wtPath))
    seenLabels.add(label.toLowerCase())
  }

  return sortWorktreeGroups(merged)
}

// ── Live session overlay ─────────────────────────────────────────────────────
// The backend tree is a snapshot (sessions with >=1 message, refreshed on a
// turn boundary). For parity with the flat Recents list — instant insertion of
// a freshly-created session and the live "working" arc — we overlay the live
// `$sessions` store onto the tree at render time. This is ADDITIVE only: the
// backend still owns membership, structure, counts, and history. The overlay
// just places rows already present in `$sessions` into the project/lane the
// backend would put them in, using the same id scheme. Worktree/kanban folding
// needs the backend common-root probe, so those rows are left for the next
// tree refresh; the common case (a new main-checkout session) overlays here.

const NO_OWNERS: ReadonlyMap<string, string> = new Map()

/** True when `target` equals `folder` or is nested under it (segment-wise, NFC- and Windows-case-aware). */
export function isPathUnder(folder: string, target: string): boolean {
  const f = comparisonSegments(folder)
  const t = comparisonSegments(target)

  if (!f.length || f.length > t.length) {
    return false
  }

  return f.every((seg, i) => seg === t[i])
}

/**
 * The project a live session belongs to (overview membership) — explicit project
 * by longest-prefix folder, else the repo root (the auto-project id). An IN-TREE
 * linked worktree (`<repoRoot>/.worktrees/<slug>`) belongs to the SAME project as
 * its repo root (the root is right there in the path), so a freshly-created
 * worktree session — e.g. from "convert a branch" / "new worktree" — surfaces in
 * the overview at once instead of waiting for the next backend refresh. Returns
 * null only for sessions we genuinely can't place from the row alone: cwd-less,
 * kanban-task worktrees (they fold into the kanban bucket), or a worktree that
 * lives OUTSIDE the repo root (a sibling dir) AND under no explicit project
 * folder. An explicit-project folder match always places the row — even when
 * the row's cwd sits outside its recorded repo root (a mid-session relocation,
 * or a sibling worktree of a project repo), the folder match is authoritative;
 * only the repo-root AUTO-project fallback needs cwd-under-root confidence.
 * When the backend tree already claims the row (`owners`, see
 * {@link projectOwnerBySessionId}), that owner wins over the cwd walk so a
 * sibling worktree under an umbrella folder files with its repo project.
 */
function explicitProjectIdForSession(session: SessionInfo, explicitProjects: ProjectInfo[]): null | string | undefined {
  const explicitId = session.project_id

  if (explicitId === '') {
    return null
  }

  if (typeof explicitId !== 'string' || !explicitId.trim()) {
    return undefined
  }

  return explicitProjects.find(project => !project.archived && project.id === explicitId)?.id
}

export function liveSessionProjectId(
  session: SessionInfo,
  explicitProjects: ProjectInfo[],
  owners: ReadonlyMap<string, string> = NO_OWNERS
): null | string {
  const owner = owners.get(session.id)

  if (owner && owner !== NO_PROJECT_ID) {
    return owner
  }

  // Explicit project assignment (DB `sessions.project_id`) stays authoritative even
  // when a session lives outside the loaded first 25 (`owners` only holds loaded/shelf ids).
  const explicitMatch = explicitProjectIdForSession(session, explicitProjects)

  if (explicitMatch !== undefined) {
    return explicitMatch
  }

  const cwd = (session.cwd || '').trim()
  // A session may carry only a git_repo_root and no cwd — older/imported rows,
  // or ones captured before cwd tracking. The backend still groups those by repo
  // root, so anchor on it here too; otherwise the sidebar files the row under a
  // project but the color derivation drops it (the "grouped but grey" bug).
  const repoRoot = (session.git_repo_root || '').trim() || cwd
  const anchor = cwd || repoRoot

  if (!anchor || kanbanWorktreeDir(anchor)) {
    return null
  }

  let projectId = ''
  let bestLen = -1

  for (const project of explicitProjects) {
    if (project.archived) {
      continue
    }

    for (const folder of project.folders ?? []) {
      if (isPathUnder(folder.path, cwd) || isPathUnder(folder.path, repoRoot)) {
        const len = segments(folder.path).length

        if (len > bestLen) {
          bestLen = len
          projectId = project.id
        }
      }
    }
  }

  if (projectId) {
    return projectId
  }

  // AUTO-project fallback (the repo root itself): with a cwd present it must
  // sit under the repo root (a sibling worktree outside the root can't be
  // placed from the row alone); a root-only session skips this — the root IS
  // the anchor.
  if (cwd && !isPathUnder(repoRoot, cwd)) {
    return null
  }

  return repoRoot
}

/** The lane a row files under: Home when the backend filed it there or it is
 *  detached (cwd-less), else its live project. */
export function sessionBucketId(
  session: SessionInfo,
  explicitProjects: ProjectInfo[],
  owners: ReadonlyMap<string, string> = NO_OWNERS
): null | string {
  if (ownerOf(owners, session) === NO_PROJECT_ID) {
    return NO_PROJECT_ID
  }

  return liveSessionProjectId(session, explicitProjects, owners) ?? (isDetachedSession(session) ? NO_PROJECT_ID : null)
}

/**
 * The ONE row-level project-filter rule the flat list and the project lanes
 * narrow by. Detached (cwd-less) rows belong to the Home bucket
 * (`NO_PROJECT_ID`, like the overview preview overlay) — filing them under
 * `''` meant filtering to Home hid Home's own rows.
 */
export function sessionMatchesProjectFilter(
  session: SessionInfo,
  filter: readonly string[],
  explicitProjects: ProjectInfo[],
  owners: ReadonlyMap<string, string> = NO_OWNERS
): boolean {
  if (!filter.length) {
    return true
  }

  const id = sessionBucketId(session, explicitProjects, owners)

  return id !== null && filter.includes(id)
}

/**
 * The color a session inherits from its owning project — the explicit project
 * whose folder is the longest prefix of the session's cwd/repo-root, when that
 * project carries a user-set color. Auto-promoted repo projects have no color
 * unless the user set one, so a session only tints when it belongs to a colored
 * project (inheritance is opt-in by coloring the project). Reuses
 * {@link liveSessionProjectId} so the color follows the SAME membership the
 * sidebar groups by; returns null for rootless / kanban / out-of-tree rows and
 * for sessions under an uncolored (or auto) project.
 */
export function sessionProjectColor(
  session: SessionInfo,
  projects: ProjectInfo[],
  owners: ReadonlyMap<string, string> = NO_OWNERS
): null | string {
  const projectId = liveSessionProjectId(session, projects, owners)

  if (!projectId) {
    return null
  }

  return projects.find(project => project.id === projectId)?.color ?? null
}

/**
 * Membership in a project-tree snapshot is backend-resolved: in particular,
 * the git probe can identify a sibling worktree even while its persisted row
 * has not yet been backfilled with `git_repo_root`. Keep that answer when the
 * live cache refreshes the same row instead of re-inferring ownership from its
 * cwd (which can make an umbrella project claim it as well).
 */
export function projectOwnerBySessionId(projects: SidebarProjectTree[]): ReadonlyMap<string, string> {
  const owners = new Map<string, string>()

  for (const project of projects) {
    const ids = [
      ...(project.sessionIds ?? []),
      // Older backends only carry the rows themselves.
      ...(project.previewSessions ?? []).map(session => session.id),
      ...(project.shelfSessions ?? []).map(session => session.id),
      ...project.repos.flatMap(repo => repo.groups.flatMap(group => group.sessions.map(session => session.id)))
    ]

    for (const id of ids) {
      owners.set(id, project.id)
    }
  }

  return owners
}

/**
 * Every id a row has answered to. Compression rotates a chat's live id (root ->
 * tip), so the snapshot and the live cache can each hold a different segment
 * of one conversation; the projected row carries its lineage root and chain.
 */
/**
 * The gateway profile a row belongs to. Session ids are unique only within one profile's database,
 * so rows of two owners are never the same conversation, even under one durable id. The default
 * treats every row as one owner (a single gateway's tree).
 */
export type SessionOwnerKey = (session: SessionInfo) => string

const ONE_OWNER: SessionOwnerKey = () => ''

const lineageIds = (session: SessionInfo): string[] => [
  session.id,
  ...(session._lineage_root_id ? [session._lineage_root_id] : []),
  ...(session._lineage_ids ?? [])
]

const conversationIds = (session: SessionInfo, ownerKey: SessionOwnerKey = ONE_OWNER): string[] => {
  const owner = ownerKey(session)

  return lineageIds(session).map(id => `${owner}\0${id}`)
}

/** A predicate matching any row that is the same conversation as `session`. */
function sameConversationAs(session: SessionInfo, ownerKey?: SessionOwnerKey): (row: SessionInfo) => boolean {
  const ids = new Set(conversationIds(session, ownerKey))

  return row => conversationIds(row, ownerKey).some(id => ids.has(id))
}

/** The snapshot's owner for a live row, found by any id its conversation has had. */
function ownerOf(owners: ReadonlyMap<string, string>, session: SessionInfo): string | undefined {
  for (const id of lineageIds(session)) {
    const owner = owners.get(id)

    if (owner) {
      return owner
    }
  }

  return undefined
}

/** Rows minus any that repeat an earlier row's conversation (first wins). */
export function uniqueConversations(rows: SessionInfo[], ownerKey?: SessionOwnerKey): SessionInfo[] {
  const seen = new Set<string>()

  return rows.filter(row => {
    const ids = conversationIds(row, ownerKey)

    if (ids.some(id => seen.has(id))) {
      return false
    }

    ids.forEach(id => seen.add(id))

    return true
  })
}

const upsertSession = (rows: SessionInfo[], session: SessionInfo, ownerKey?: SessionOwnerKey): SessionInfo[] => {
  const isSame = sameConversationAs(session, ownerKey)

  return [session, ...rows.filter(row => !isSame(row))].sort((a, b) => sessionRecency(b) - sessionRecency(a))
}

/** A live row's placement path, with an exact repo-root fallback when cwd is absent. */
function livePathForRepo(repoRoot: string, session: SessionInfo): string {
  const cwd = (session.cwd || '').trim()

  const persistedRoot = (session.git_repo_root || '').trim()
  if (isShare(cwd) && persistedRoot && checkoutKey(persistedRoot) !== checkoutKey(repoRoot)) {
    return ''
  }
  if (cwd) {
    return cwd
  }

  return persistedRoot && pathKey(persistedRoot) === pathKey(repoRoot) ? persistedRoot : ''
}

/**
 * The lane a live session belongs to WITHIN a known repo root, by path. A fresh
 * row normally uses cwd; older/imported rows can carry only git_repo_root, which
 * still identifies the main checkout exactly. Mirrors the backend's lane ids:
 * main checkout -> branch lane, `.worktrees/t_<hex>` -> kanban, any other
 * `.worktrees/<slug>` -> that worktree's own lane.
 */
function liveLaneForRepo(
  repoRoot: string,
  session: SessionInfo,
  lanes: SidebarSessionGroup[]
): null | SidebarSessionGroup {
  const sessionPath = livePathForRepo(repoRoot, session)

  if (!sessionPath || !isPathUnder(repoRoot, sessionPath)) {
    return null
  }

  // Match only a marker directly below the repository on a share. Nested
  // folders named .worktrees must not move a live chat when history reloads.
  const underRoot = (candidate: string) => checkoutKey(candidate) === checkoutKey(repoRoot)
  const share = isShare(sessionPath)
  if (share) {
    const nested = sessionPath.match(/^(.*?)[/\\]\.claude[/\\]worktrees[/\\]([^/\\]+)/)
    if (nested && underRoot(nested[1])) {
      return {
        id: checkoutId(repoRoot, nested[0]),
        isMain: false,
        isGit: false,
        label: nested[2],
        path: nested[0],
        sessions: []
      }
    }
  }

  const wt = share
    ? sessionPath.match(/^(.*?[/\\]\.worktrees)[/\\]([^/\\]+)/)
    : sessionPath.match(/^(.*[/\\]\.worktrees)[/\\]([^/\\]+)/)

  if (wt && (!share || checkoutKey(wt[1]) === checkoutKey(repoRoot) + '/.worktrees')) {
    const [worktreeRoot, worktreesDir, slug] = [wt[0], wt[1], wt[2]]

    return /^t_[0-9a-f]+$/.test(slug)
      ? {
          id: `${shareId(repoRoot)}::kanban`,
          isKanban: true,
          isMain: false,
          label: 'kanban',
          path: worktreesDir,
          sessions: []
        }
      : {
          id: checkoutId(repoRoot, worktreeRoot),
          isMain: false,
          ...(isShare(worktreeRoot) ? { isGit: false } : {}),
          label: slug,
          path: worktreeRoot,
          sessions: []
        }
  }

  // A case-only match is inconclusive on a share. Preserve the actual folder
  // instead of moving the live chat to main or to a different checkout.
  if (isShare(sessionPath) && lanes.some(g => !g.isMain && !g.isKanban && g.path && isPathUnder(g.path, sessionPath))) {
    return {
      id: checkoutId(repoRoot, sessionPath),
      isGit: false,
      isMain: false,
      label: baseName(sessionPath) || sessionPath,
      path: sessionPath,
      sessions: []
    }
  }

  const branch = (session.git_branch || '').trim() || DEFAULT_BRANCH_LABEL

  return { id: branchLaneId(repoRoot, branch), isMain: true, label: branch, path: repoRoot, sessions: [] }
}

const NO_REMOVED: ReadonlySet<string> = new Set()

/**
 * Reconcile ONE repo's lanes against the live `$sessions` cache: evict
 * deleted/archived rows (`removed`) and inject freshly-created ones, so a lane
 * mutates exactly like the flat Recents list. The backend snapshot stays the
 * datasource for structure and off-page history; this is the optimistic layer
 * on top (Apollo-style), reconciled away on the next snapshot refresh. Returns
 * the same repo ref when nothing changes (memo-stable).
 */
export function computeProjectPageTail(
  project: Pick<SidebarProjectTree, 'previewSessions' | 'repos'>
): ProjectPageTail | null {
  let tail: ProjectPageTail | null = null
  let foundLaneRow = false

  const consider = (session: SessionInfo) => {
    const ts = sessionRecency(session)
    const id = session.id || ''

    if (!tail || ts < tail.ts || (ts === tail.ts && id < tail.id)) {
      tail = { id, ts }
    }
  }

  for (const repo of project.repos) {
    for (const group of repo.groups) {
      for (const session of group.sessions) {
        foundLaneRow = true
        consider(session)
      }
    }
  }

  // Overview nodes before drill-in completes have empty lanes and carry page 1 in `previewSessions`.
  if (!foundLaneRow) {
    for (const session of project.previewSessions ?? []) {
      consider(session)
    }
  }

  return tail
}

function isOlderThanPageTail(session: SessionInfo, tail: ProjectPageTail | null): boolean {
  if (!tail) {
    return false
  }

  const ts = sessionRecency(session)

  return ts < tail.ts || (ts === tail.ts && (session.id || '') < tail.id)
}

function nextUnloadedCount(
  existedInRepo: boolean,
  unloaded: number,
  session: SessionInfo,
  pageTail: ProjectPageTail | null,
  knownSnapshotIds?: ReadonlySet<string>
): number {
  if (existedInRepo || unloaded <= 0) {
    return unloaded
  }

  return Boolean(knownSnapshotIds?.has(session.id)) || isOlderThanPageTail(session, pageTail) ? unloaded - 1 : unloaded
}

function isRunningShelfRow(session: SessionInfo): boolean {
  return session.is_running !== undefined ? Boolean(session.is_running) : Boolean(session.is_active)
}

function isBehindPagedTail(
  session: SessionInfo,
  hasMore: boolean | undefined,
  pageTail: ProjectPageTail | null,
  lanes: readonly SidebarSessionGroup[],
  isSame: (candidate: SessionInfo) => boolean
): boolean {
  if (!hasMore || !pageTail || session.is_running || !isOlderThanPageTail(session, pageTail)) {
    return false
  }

  return !lanes.some(group => group.sessions.some(isSame))
}

function evictFromOtherLanes(
  lanes: readonly SidebarSessionGroup[],
  target: SidebarSessionGroup,
  isSame: (candidate: SessionInfo) => boolean
): boolean {
  let evicted = false

  for (const group of lanes) {
    if (group === target) {
      continue
    }

    const idx = group.sessions.findIndex(isSame)

    if (idx >= 0) {
      evicted = true
      group.sessions = [...group.sessions.slice(0, idx), ...group.sessions.slice(idx + 1)]
    }
  }

  return evicted
}

function resolveRepoPageTail(
  repo: SidebarWorkspaceTree,
  options: { hasMore?: boolean; pageTail?: ProjectPageTail | null }
): ProjectPageTail | null {
  if (options.pageTail !== undefined) {
    return options.pageTail
  }

  return options.hasMore ? computeProjectPageTail({ repos: [repo] }) : null
}

function matchingCheckout(
  lanes: SidebarSessionGroup[],
  repoRootKey: string,
  sessionPath: string,
  isSame: (row: SessionInfo) => boolean
) {
  const sessionKey = checkoutKey(sessionPath)
  let match: SidebarSessionGroup | undefined
  let longest = 0

  // The stored chat can name a verified checkout through a junction. A string
  // prefix cannot place it more accurately until the chat actually moves.
  if (isShare(sessionPath)) {
    const saved = lanes.find(
      lane =>
        !lane.isMain && !lane.isKanban && lane.sessions.some(row => isSame(row) && checkoutKey(row.cwd) === sessionKey)
    )

    if (saved) {
      return saved
    }
  }

  for (const lane of lanes) {
    const key = checkoutKey(lane.path)

    if (key.length <= longest || key === repoRootKey) {
      continue
    }

    if (sessionKey === key || sessionKey.startsWith(key + '/')) {
      longest = key.length
      match = lane
    }
  }

  return match
}

export function overlayRepoLanes(
  repo: SidebarWorkspaceTree,
  live: SessionInfo[],
  removed: ReadonlySet<string> = NO_REMOVED,
  options: { hasMore?: boolean; knownSnapshotIds?: ReadonlySet<string>; pageTail?: ProjectPageTail | null } = {}
): SidebarWorkspaceTree {
  const repoRootKey = checkoutKey(repo.path)
  let changed = false
  const prevLoaded = repo.groups.reduce((n, g) => n + g.sessions.length, 0)
  let unloaded = Math.max(0, repo.sessionCount - prevLoaded)
  const pageTail = resolveRepoPageTail(repo, options)
  // Lanes that arrived with no rows are not eviction casualties — they're real
  // structure (a `git worktree list` lane, or one whose sessions are pinned
  // away). The prune below is only allowed to drop lanes IT emptied.
  const emptyOnInput = new Set(repo.groups.filter(g => !g.sessions.length).map(g => g.id))

  // Snapshot lanes minus anything the user just deleted/archived.
  const lanes = repo.groups.map(g => {
    if (!removed.size) {
      return { ...g, sessions: [...g.sessions] }
    }

    const kept = g.sessions.filter(s => !removed.has(s.id))

    changed ||= kept.length !== g.sessions.length

    return { ...g, sessions: kept }
  })

  for (const session of live) {
    const sessionPath = livePathForRepo(repo.path ?? '', session)

    if (removed.has(session.id) || !sessionPath) {
      continue
    }

    const isSame = sameConversationAs(session)

    if (isBehindPagedTail(session, options.hasMore, pageTail, lanes, isSame)) {
      continue
    }

    // (1) Join an EXISTING worktree lane by its own path. A linked worktree can
    // live anywhere on disk (often a repo sibling, e.g. `repo-ci`), so nesting
    // under the repo root isn't reliable — but the lane carries its real dir.
    // Longest match wins; skip the root lane so an in-tree `.worktrees/<slug>`
    // session isn't swallowed by main.
    let lane = matchingCheckout(lanes, repoRootKey, sessionPath, isSame)

    // (2) Else place under the repo root via a computed lane (main / branch /
    // in-tree `.worktrees` / kanban). Match by id, then path (the backend may
    // key a worktree lane off the git-probed root OR a branch-style id), then
    // the main-lane label; create it when the snapshot lacked it.
    if (!lane) {
      const placed = repo.path ? liveLaneForRepo(repo.path, session, lanes) : null

      if (!placed) {
        continue
      }

      const placedKey = checkoutKey(placed.path)

      lane =
        lanes.find(g => g.id === placed.id) ??
        (placed.isMain
          ? lanes.find(g => g.isMain && g.label.toLowerCase() === placed.label.toLowerCase())
          : undefined) ??
        // Non-git backend heuristic (`project_tree._place_by_heuristic`): one
        // isMain lane keyed by the folder path itself (id === path, label =
        // basename) — not `::branch::<name>`. Live placement always emits
        // `::branch::main` / label "main", so id+label miss and used to FORK a
        // phantom second main lane with the same sessions. Prefer the existing
        // path-keyed main lane when present.
        (placed.isMain && placedKey
          ? lanes.find(
              g =>
                g.isMain &&
                checkoutKey(g.path) === placedKey &&
                !g.id.includes('::branch::') &&
                !g.id.includes('::kanban')
            )
          : undefined) ??
        (!placed.isMain && placedKey ? lanes.find(g => checkoutKey(g.path) === placedKey) : undefined)

      if (!lane) {
        lane = { ...placed, sessions: [] }
        lanes.push(lane)
      }
    }

    // Evict the session from any OTHER lane the backend snapshot may have
    // placed it in (e.g. a turn that moved the session's cwd from main to a
    // new worktree — the overlay places it into the worktree lane, but without
    // this eviction the stale main-lane entry persists and the session appears
    // under both groups until the next backend tree refresh).
    const evicted = evictFromOtherLanes(lanes, lane, isSame)
    const existedInRepo = lane.sessions.some(isSame) || evicted
    changed ||= evicted

    unloaded = nextUnloadedCount(existedInRepo, unloaded, session, pageTail, options.knownSnapshotIds)

    lane.sessions = upsertSession(lane.sessions, session)
    changed = true
  }

  if (!changed) {
    return repo
  }

  // Drop lanes emptied by eviction (the server only emits non-empty lanes; the
  // git-worktree enhancer re-adds any still-real worktree as an empty lane).
  const groups = sortWorktreeGroups(lanes.filter(g => g.sessions.length > 0 || emptyOnInput.has(g.id)))

  return { ...repo, groups, sessionCount: groups.reduce((n, g) => n + g.sessions.length, 0) + unloaded }
}

/**
 * Home's overlay: a plain upsert into its single lane of the live sessions
 * that are detached or that the owner map already files in Home — a brand-new
 * project-less chat shows the instant it's created, and a chat the backend put
 * in Home despite its cwd (the bare home dir, a deleted workspace) shows even
 * though the unhydrated tree carries only its id (#139909). A chat the owner
 * map gives to a named project stays out, even while its live copy is briefly
 * detached (else it lists in both places).
 */
function overlayHomeLane(
  project: SidebarProjectTree,
  live: SessionInfo[],
  removed: ReadonlySet<string>,
  owners: ReadonlyMap<string, string>,
  ownerKey?: SessionOwnerKey
): SidebarProjectTree {
  const ownedElsewhere = (session: SessionInfo): boolean => {
    const owner = ownerOf(owners, session)

    return Boolean(owner) && owner !== NO_PROJECT_ID
  }

  const belongs = (session: SessionInfo): boolean => !removed.has(session.id) && !ownedElsewhere(session)
  const lane = project.repos[0]?.groups[0]
  const prevLoaded = lane?.sessions.length ?? 0
  let unloaded = Math.max(0, project.sessionCount - prevLoaded)
  const pageTail =
    project.pageTail !== undefined ? project.pageTail : project.hasMore ? computeProjectPageTail(project) : null

  const homed = (session: SessionInfo): boolean =>
    isDetachedSession(session) || ownerOf(owners, session) === NO_PROJECT_ID

  const kept = (lane?.sessions ?? []).filter(belongs)
  const arrivals = live.filter(session => {
    if (!homed(session) || !belongs(session)) {
      return false
    }

    if (
      project.hasMore &&
      pageTail &&
      !session.is_running &&
      isOlderThanPageTail(session, pageTail) &&
      !kept.some(sameConversationAs(session, ownerKey))
    ) {
      return false
    }

    return true
  })

  if (!arrivals.length && kept.length === (lane?.sessions.length ?? 0)) {
    return project
  }

  const knownSnapshotIds = new Set(project.sessionIds ?? [])

  for (const session of arrivals) {
    const existed = kept.some(sameConversationAs(session, ownerKey))

    if (
      !existed &&
      unloaded > 0 &&
      (knownSnapshotIds.has(session.id) ||
        ownerOf(owners, session) === NO_PROJECT_ID ||
        isOlderThanPageTail(session, pageTail))
    ) {
      unloaded -= 1
    }
  }

  const sessions = arrivals.reduce((rows, session) => upsertSession(rows, session, ownerKey), kept)
  const totalCount = sessions.length + unloaded
  const nextLane = {
    id: NO_PROJECT_ID,
    label: project.label,
    path: null,
    ...(lane?.sessionCount !== undefined ? { sessionCount: totalCount } : {}),
    sessions
  }

  return {
    ...project,
    ...(pageTail !== null ? { pageTail } : {}),
    repos: [{ id: NO_PROJECT_ID, label: project.label, path: null, groups: [nextLane], sessionCount: totalCount }],
    sessionCount: totalCount
  }
}

/**
 * Drop matching sessions from every lane (and the overview preview) of a
 * project subtree, recounting as lanes shrink. Used to keep pinned sessions out
 * of the project lists: a pin belongs to the Pinned section, not to both. The
 * predicate — rather than an id set — lets the caller match a pin on its
 * durable lineage-root id as well as the live one.
 *
 * Lanes SURVIVE being emptied. A worktree is structure (it exists on disk, you
 * can still start work in it); pinning its last chat must not delete the branch
 * from the tree — same reason the `git worktree list` enhancer injects lanes
 * that never had a session. Only the rows move. Memo-stable: returns the same
 * ref when nothing matched.
 */
export function excludeProjectSessions(
  project: SidebarProjectTree,
  isExcluded: (session: SessionInfo) => boolean
): SidebarProjectTree {
  let changed = false
  const excludedLaneIds = new Set<string>()
  const prevTotalLoaded = project.repos.reduce(
    (sum, repo) => sum + repo.groups.reduce((n, group) => n + group.sessions.length, 0),
    0
  )

  const repos = project.repos.map(repo => {
    let repoChanged = false
    const prevRepoLoaded = repo.groups.reduce((n, group) => n + group.sessions.length, 0)
    const repoUnloaded = Math.max(0, repo.sessionCount - prevRepoLoaded)

    const groups = repo.groups.map(group => {
      const sessions = group.sessions.filter(session => {
        if (isExcluded(session)) {
          excludedLaneIds.add(session.id)
          return false
        }

        return true
      })

      if (sessions.length === group.sessions.length) {
        return group
      }

      repoChanged = true
      const removedHere = group.sessions.length - sessions.length

      return {
        ...group,
        ...(group.sessionCount !== undefined
          ? { sessionCount: Math.max(sessions.length, group.sessionCount - removedHere) }
          : {}),
        sessions
      }
    })

    if (!repoChanged) {
      return repo
    }

    changed = true

    return { ...repo, groups, sessionCount: groups.reduce((n, group) => n + group.sessions.length, 0) + repoUnloaded }
  })

  const previewSessions = project.previewSessions?.filter(session => !isExcluded(session))
  const shelfSessions = project.shelfSessions?.filter(session => !isExcluded(session))
  const excludedExtraIds = new Set<string>()

  for (const session of project.shelfSessions ?? []) {
    if (isExcluded(session) && !excludedLaneIds.has(session.id)) {
      excludedExtraIds.add(session.id)
    }
  }

  if (prevTotalLoaded === 0) {
    for (const session of project.previewSessions ?? []) {
      if (isExcluded(session) && !excludedLaneIds.has(session.id)) {
        excludedExtraIds.add(session.id)
      }
    }
  }

  changed ||= previewSessions?.length !== project.previewSessions?.length
  changed ||= shelfSessions?.length !== project.shelfSessions?.length

  if (!changed) {
    return project
  }

  const pageTail =
    project.pageTail !== undefined ? project.pageTail : project.hasMore ? computeProjectPageTail(project) : undefined
  const nextSessionCount =
    prevTotalLoaded > 0
      ? Math.max(0, repos.reduce((n, repo) => n + repo.sessionCount, 0) - excludedExtraIds.size)
      : Math.max(0, project.sessionCount - excludedExtraIds.size)

  return {
    ...project,
    ...(pageTail !== undefined ? { pageTail } : {}),
    previewSessions,
    repos,
    sessionCount: nextSessionCount,
    ...(project.shelfSessions !== undefined ? { shelfSessions } : {})
  }
}

/** Project-level overlay: {@link overlayRepoLanes} across every repo subtree. */
export function overlayLiveLanes(
  project: SidebarProjectTree,
  live: SessionInfo[],
  removed: ReadonlySet<string> = NO_REMOVED,
  authoritativeOwners: ReadonlyMap<string, string> = NO_OWNERS,
  ownerKey?: SessionOwnerKey
): SidebarProjectTree {
  const shelfActive = (project.shelfSessions ?? [])
    .filter(session => isRunningShelfRow(session) && !removed.has(session.id))
    .map(session => (session.is_running ? session : { ...session, is_running: true }))
  const combinedLive = shelfActive.length ? uniqueConversations([...live, ...shelfActive], ownerKey) : live

  if (project.isNoProject) {
    return overlayHomeLane(project, combinedLive, removed, authoritativeOwners, ownerKey)
  }

  let changed = false

  const projectLive = combinedLive.filter(session => {
    const owner = ownerOf(authoritativeOwners, session)

    return !owner || owner === project.id
  })

  const knownSnapshotIds = new Set(project.sessionIds ?? [])
  const pageTail =
    project.pageTail !== undefined ? project.pageTail : project.hasMore ? computeProjectPageTail(project) : null
  const repos = project.repos.map(repo => {
    const next = overlayRepoLanes(repo, projectLive, removed, {
      hasMore: project.hasMore,
      knownSnapshotIds,
      pageTail
    })

    changed ||= next !== repo

    return next
  })

  if (!changed) {
    return project
  }

  return {
    ...project,
    ...(pageTail !== null ? { pageTail } : {}),
    repos,
    sessionCount: repos.reduce((n, repo) => n + repo.sessionCount, 0)
  }
}

/**
 * Keep the project drill-in consistent with the overview while its separate
 * full-tree request is stale or still loading. The live cache remains the
 * freshest copy when both sources contain a row; overview previews only fill
 * sessions that are missing from that cache.
 */
export function reconcileEnteredProjectSessions(
  live: SessionInfo[],
  previewSessions: SessionInfo[] | undefined,
  ownerKey?: SessionOwnerKey
): SessionInfo[] {
  if (!previewSessions?.length) {
    return live
  }

  const liveIds = new Set(live.flatMap(session => conversationIds(session, ownerKey)))

  const missingPreviews = previewSessions.filter(
    session => !conversationIds(session, ownerKey).some(id => liveIds.has(id))
  )

  return missingPreviews.length ? [...live, ...missingPreviews] : live
}

interface PreviewOverlayOptions {
  ownerKey?: SessionOwnerKey
  removed?: ReadonlySet<string>
  /** The active sort key as an id order; recency when empty. */
  rankIds?: readonly string[]
}

/** Merge live sessions into per-project overview previews, keyed by project id. */
export function overlayLivePreviews(
  projects: SidebarProjectTree[],
  live: SessionInfo[],
  explicitProjects: ProjectInfo[],
  limit: number,
  { ownerKey, removed = NO_REMOVED, rankIds }: PreviewOverlayOptions = {}
): Record<string, SessionInfo[]> {
  const byProject = new Map<string, SessionInfo[]>()
  const authoritativeOwners = projectOwnerBySessionId(projects)

  for (const session of live) {
    if (removed.has(session.id)) {
      continue
    }

    const projectId = ownerOf(authoritativeOwners, session) ?? sessionBucketId(session, explicitProjects)

    if (!projectId) {
      continue
    }

    const arr = byProject.get(projectId) ?? []
    arr.push(session)
    byProject.set(projectId, arr)
  }

  const out: Record<string, SessionInfo[]> = {}

  for (const node of projects) {
    const liveRows = byProject.get(node.id) ?? []
    const base = (node.previewSessions ?? []).filter(session => !removed.has(session.id))
    const runningShelf = (node.shelfSessions ?? []).filter(
      session => isRunningShelfRow(session) && !removed.has(session.id)
    )

    if (!liveRows.length && !base.length && !runningShelf.length) {
      continue
    }

    // Live rows take precedence (fresher title/activity/working state), and a
    // compressed chat's live tip stands in for the snapshot's older segment.
    const pool = uniqueConversations([...liveRows, ...runningShelf, ...base], ownerKey).sort(
      (a, b) => sessionRecency(b) - sessionRecency(a)
    )

    out[node.id] = rankSessions(pool, rankIds).slice(0, limit)
  }

  return out
}

function mergeSessionListsUnique(primary: SessionInfo[], secondary: SessionInfo[]): SessionInfo[] {
  const seen = new Set<string>()
  const merged: SessionInfo[] = []

  for (const row of [...primary, ...secondary]) {
    if (!seen.has(row.id)) {
      seen.add(row.id)
      merged.push(row)
    }
  }

  return merged.sort((a, b) => sessionRecency(b) - sessionRecency(a))
}

function mergeProjectRepos(
  primaryRepos: SidebarWorkspaceTree[],
  secondaryRepos: SidebarWorkspaceTree[]
): SidebarWorkspaceTree[] {
  const byId = new Map<string, SidebarWorkspaceTree>()
  const order: string[] = []
  const claimedIds = new Set<string>()

  for (const repo of primaryRepos) {
    const groups = repo.groups.map(group => {
      const unique: SessionInfo[] = []

      for (const session of group.sessions) {
        if (!session.id || !claimedIds.has(session.id)) {
          if (session.id) {
            claimedIds.add(session.id)
          }

          unique.push(session)
        }
      }

      return { ...group, sessions: unique }
    })

    byId.set(repo.id, { ...repo, groups })
    order.push(repo.id)
  }

  for (const repo of secondaryRepos) {
    const filteredGroups = repo.groups.map(group => {
      const sessions: SessionInfo[] = []

      for (const session of group.sessions) {
        if (!session.id || !claimedIds.has(session.id)) {
          if (session.id) {
            claimedIds.add(session.id)
          }

          sessions.push(session)
        }
      }

      return { ...group, sessions }
    })

    const existing = byId.get(repo.id)

    if (!existing) {
      byId.set(repo.id, { ...repo, groups: filteredGroups })
      order.push(repo.id)
      continue
    }

    const groupMap = new Map(existing.groups.map(group => [group.id, group]))

    for (const group of filteredGroups) {
      const target = groupMap.get(group.id)

      if (!target) {
        if (group.sessions.length > 0) {
          existing.groups.push(group)
          groupMap.set(group.id, group)
        }
      } else {
        target.sessions = mergeSessionListsUnique(target.sessions, group.sessions)
        if (target.sessionCount === undefined && group.sessionCount !== undefined) {
          target.sessionCount = group.sessionCount
        }
      }
    }
  }

  return order.map(id => byId.get(id)!).filter(Boolean)
}

/** Append a cursor-fetched older page onto an already-loaded paged project tree without duplicates. */
export function mergePagedProjectTreePage(
  existing: SidebarProjectTree,
  nextPage: SidebarProjectTree
): SidebarProjectTree {
  const repos = mergeProjectRepos(existing.repos, nextPage.repos)
  const sessionIds = Array.from(new Set([...(existing.sessionIds ?? []), ...(nextPage.sessionIds ?? [])]))
  const hasMore = nextPage.hasMore ?? false

  return {
    ...existing,
    hasMore,
    lastActive: Math.max(existing.lastActive ?? 0, nextPage.lastActive ?? 0),
    nextCursor: nextPage.nextCursor ?? null,
    pageTail: hasMore ? computeProjectPageTail({ repos }) : null,
    repos,
    sessionCount: Math.max(existing.sessionCount, nextPage.sessionCount),
    sessionIds,
    totalTokens: nextPage.totalTokens ?? existing.totalTokens
  }
}

function repoSessionIds(repos: readonly SidebarWorkspaceTree[]): Set<string> {
  const ids = new Set<string>()

  for (const repo of repos) {
    for (const group of repo.groups) {
      for (const session of group.sessions) {
        if (session.id) {
          ids.add(session.id)
        }
      }
    }
  }

  return ids
}

/** Prepend a fresh page-1 snapshot onto a project tree that already loaded older pages, keeping the
 *  loaded tail and tail cursor intact so a new chat arrival never collapses the user's scroll depth.
 *  Resets cleanly to `freshHead` when the project shrank (possible external deletion on an older page)
 *  or when `freshHead` has zero overlap with previously loaded rows while `freshHead.hasMore` is true
 *  (a >=page-size burst where preserving the old tail cursor would permanently skip the gap). */
export function mergePagedProjectHead(existing: SidebarProjectTree, freshHead: SidebarProjectTree): SidebarProjectTree {
  const freshIds = repoSessionIds(freshHead.repos)
  const existingIds = repoSessionIds(existing.repos)
  const hadLoadedTail = existingIds.size > freshIds.size
  const overlapsExisting = Array.from(freshIds).some(id => existingIds.has(id))
  const contiguous = !freshHead.hasMore || overlapsExisting
  const unexpectedShrink = freshHead.sessionCount < existing.sessionCount

  if (!hadLoadedTail || !contiguous || unexpectedShrink) {
    return freshHead
  }

  const repos = mergeProjectRepos(freshHead.repos, existing.repos)
  const mergedLoadedCount = repoSessionIds(repos).size
  const keptOlderTail = mergedLoadedCount > freshIds.size
  const sessionIds = Array.from(new Set([...(freshHead.sessionIds ?? []), ...(existing.sessionIds ?? [])]))

  // An unpaged list has no cursor: where it ends short of the total, only the fresh page can load the rest.
  const endsShort = existing.hasMore === undefined && mergedLoadedCount < freshHead.sessionCount
  const paging = keptOlderTail && !endsShort ? existing : freshHead
  const hasMore = paging.hasMore ?? false

  return {
    ...freshHead,
    hasMore,
    nextCursor: paging.nextCursor ?? null,
    pageTail: hasMore ? computeProjectPageTail({ repos }) : null,
    repos,
    sessionIds
  }
}
