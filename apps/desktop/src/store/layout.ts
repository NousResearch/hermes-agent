import { atom, computed, type ReadableAtom, type WritableAtom } from 'nanostores'

import { togglePaneReveal } from '@/components/pane-shell'
import { allPaneIds, type GroupNode } from '@/components/pane-shell/tree/model'
import { showsInSheet } from '@/components/pane-shell/tree/shows-in-sheet'
import {
  $collapsedTreeSides,
  $hiddenTreePanes,
  $layoutTree,
  isNarrowViewport,
  layoutHasRootSide,
  paneRootSide,
  restoreHiddenTreeSideTabs,
  restoreMinimizedTreeSide,
  restoreTreePane,
  rootRow,
  setTreeGroupMinimized,
  setTreeSideCollapsed,
  shownPanesInGroup,
  type TreeSide
} from '@/components/pane-shell/tree/store'
import { $routeCollapsedPanes } from '@/components/pane-shell/tree/store-route-collapse'
import { connectionScopedAtom } from '@/lib/connection-scoped'
import { LAYOUT_KEYS } from '@/lib/layout-persistence'
import { openForTyping } from '@/lib/open-for-typing'
import { type Codec, Codecs, persistentAtom } from '@/lib/persisted'
import { arraysEqual, insertUniqueId, readKey } from '@/lib/storage'
import { modeBound, modeLayout } from '@/store/interface-mode'

import { $portalAgentChatExpansion } from './agent-sidebar-preferences'
import { trackArea } from './desktop-metrics'
import { $paneStates, ensurePaneRegistered, setPaneOpen, setPaneWidthOverride } from './panes'
import { arrangePinnedChats, inPinnedOrderIds, placePinnedChat, rememberPinnedOrder } from './pinned-order'
import { $pinnedSessionIds, withoutPinIntent } from './pinned-sessions'
import { $showAllProfiles, setShowAllProfiles } from './profile'
import type { PullRequestBucket } from './pull-requests'
import type { SessionStatusBucket } from './session-dot-state'

export const SIDEBAR_DEFAULT_WIDTH = 237
export const SIDEBAR_MAX_WIDTH = 360
// Open at the same width as the sessions sidebar so the two rails match, but
// allow shrinking well below that (~30% under the old 14rem floor) for users who
// want a narrow tree.
export const FILE_BROWSER_DEFAULT_WIDTH = `${SIDEBAR_DEFAULT_WIDTH}px`
export const FILE_BROWSER_MIN_WIDTH = '10rem'
export const FILE_BROWSER_MAX_WIDTH = '20rem'

export const SIDEBAR_SESSIONS_PAGE_SIZE = 50
// The most rows one list read returns (`hermes_cli/web_routers/profiles.py`).
const SIDEBAR_SESSIONS_MAX_WINDOW = 500
// How deep the list reaches once a filter is on. A filter that only searches
// the loaded page answers the wrong question — "6 merged PRs" really meant "6
// among the last 50 rows" — so narrowing the view widens the window it reads.
export const SIDEBAR_FILTERED_PAGE_SIZE = 300

const SIDEBAR_AGENTS_GROUPED_STORAGE_KEY = 'hermes.desktop.agentsGroupedByWorkspace'
const SIDEBAR_CRON_OPEN_STORAGE_KEY = 'hermes.desktop.sidebarCronOpen'
const SIDEBAR_MESSAGING_OPEN_STORAGE_KEY = 'hermes.desktop.sidebarMessagingOpen'
const SIDEBAR_SESSION_ORDER_STORAGE_KEY = 'hermes.desktop.sessionOrder'
const SIDEBAR_SESSION_ORDER_MANUAL_STORAGE_KEY = 'hermes.desktop.sessionOrder.manual'
const SIDEBAR_GROUPING_STORAGE_KEY = 'hermes.desktop.sidebarGrouping'
const SIDEBAR_ALL_PROFILES_GROUPING_STORAGE_KEY = 'hermes.desktop.sidebarGrouping.allProfiles'
const SIDEBAR_ALL_PROFILES_AGENTS_GROUPED_STORAGE_KEY = 'hermes.desktop.sidebarAgentsGrouped.allProfiles'
const SIDEBAR_SORT_KEY_STORAGE_KEY = 'hermes.desktop.sidebarSortKey'
const SIDEBAR_ROW_META_STORAGE_KEY = 'hermes.desktop.sidebarRowMeta'
const SIDEBAR_CARD_ROWS_STORAGE_KEY = 'hermes.desktop.sidebarCardRows'
const SIDEBAR_SHOW_ALL_SESSIONS_STORAGE_KEY = 'hermes.desktop.sidebarShowAllSessions'
const SIDEBAR_STATUS_FILTER_STORAGE_KEY = 'hermes.desktop.sidebarStatusFilter'
const SIDEBAR_SHOW_ARCHIVED_STORAGE_KEY = 'hermes.desktop.sidebarShowArchived'
const SIDEBAR_HIDE_MESSAGING_STORAGE_KEY = 'hermes.desktop.sidebarHideMessaging'
const SIDEBAR_PROJECT_FILTER_STORAGE_KEY = 'hermes.desktop.sidebarProjectFilter'
const SIDEBAR_PROFILE_FILTER_STORAGE_KEY = 'hermes.desktop.sidebarProfileFilter'
const SIDEBAR_PR_FILTER_STORAGE_KEY = 'hermes.desktop.sidebarPrFilter'
const SIDEBAR_WORKSPACE_ORDER_STORAGE_KEY = 'hermes.desktop.workspaceOrder'
const SIDEBAR_WORKSPACE_PARENT_ORDER_STORAGE_KEY = 'hermes.desktop.workspaceParentOrder'
const SIDEBAR_PROJECT_ORDER_STORAGE_KEY = 'hermes.desktop.projectOrder'
const SIDEBAR_WORKSPACE_COLLAPSED_STORAGE_KEY = 'hermes.desktop.workspaceCollapsed'
const SIDEBAR_WORKSPACE_NODE_OPEN_STORAGE_KEY = 'hermes.desktop.workspaceNodeOpen'
const SIDEBAR_DISMISSED_AUTO_PROJECTS_STORAGE_KEY = 'hermes.desktop.dismissedAutoProjects'
const SIDEBAR_DISMISSED_WORKTREES_STORAGE_KEY = 'hermes.desktop.dismissedWorktrees'
const RIGHT_RAIL_ACTIVE_TAB_STORAGE_KEY = 'hermes.desktop.rightRailActiveTab'

export const CHAT_SIDEBAR_PANE_ID = 'chat-sidebar'
export const FILE_BROWSER_PANE_ID = 'file-browser'
/** The file tree's id in the LAYOUT TREE — distinct from the pane-state id
 *  above, which keys its open/width record. Toggles need both. */
export const FILES_PANE_ID = 'files'

/** Every rail tab is a preview of something, namespaced by what backs it: a
 *  path on disk, a live URL, or an id into the in-memory artifact registry. */
export type RightRailTabId = `artifact:${string}` | `file:${string}` | `url:${string}`

ensurePaneRegistered(CHAT_SIDEBAR_PANE_ID, { open: true })
ensurePaneRegistered(FILE_BROWSER_PANE_ID, { open: false })

export const $sidebarOpen: ReadableAtom<boolean> = computed(
  $paneStates,
  states => states[CHAT_SIDEBAR_PANE_ID]?.open ?? true
)

// The file tree's own toggle (⌘J), which doubles as the RIGHT side's collapse.
// Simple mode rests it closed without touching the pane record; ⌘J still opens
// it for the session.
const $fileBrowserOpenPref: ReadableAtom<boolean> = computed(
  $paneStates,
  states => states[FILE_BROWSER_PANE_ID]?.open ?? false
)

export const $fileBrowserOpen = modeBound('fileBrowserOpen', $fileBrowserOpenPref, open =>
  setPaneOpen(FILE_BROWSER_PANE_ID, open)
)

// Persisted so a relaunch reopens the same rail tab. Null when the rail has no
// tabs; a restored id with no matching tab is reconciled in the preview store.
export const $rightRailActiveTabId = persistentAtom<RightRailTabId | null>(RIGHT_RAIL_ACTIVE_TAB_STORAGE_KEY, null, {
  decode: raw => (raw ? (raw as RightRailTabId) : null),
  encode: tabId => tabId ?? ''
})

export const $sidebarWidth: ReadableAtom<number> = computed($paneStates, states => {
  const override = states[CHAT_SIDEBAR_PANE_ID]?.widthOverride

  return typeof override === 'number' ? override : SIDEBAR_DEFAULT_WIDTH
})

// Re-exported from `./pinned-sessions` so lightweight sync modules can read
// `$pinnedSessionIds` without pulling in pane-tree layout UI stores.
export { $pinnedSessionIds }

// Manual session order is CONNECTION-scoped (same gateway-isolation invariant
// as `$pinnedSessionIds` in `./pinned-sessions`).
export const $sidebarSessionOrderIds = connectionScopedAtom(
  SIDEBAR_SESSION_ORDER_STORAGE_KEY,
  [] as string[],
  Codecs.stringArray
)
export const $sidebarSessionOrderManual = connectionScopedAtom(
  SIDEBAR_SESSION_ORDER_MANUAL_STORAGE_KEY,
  false,
  Codecs.bool
)
export const $sidebarWorkspaceOrderIds = persistentAtom(
  SIDEBAR_WORKSPACE_ORDER_STORAGE_KEY,
  [] as string[],
  Codecs.stringArray
)
// Order of the top-level repo "parent" groups in the worktree tree (worktrees
// within a parent reuse $sidebarWorkspaceOrderIds).
export const $sidebarWorkspaceParentOrderIds = persistentAtom(
  SIDEBAR_WORKSPACE_PARENT_ORDER_STORAGE_KEY,
  [] as string[],
  Codecs.stringArray
)
// Manual drag-order of projects in the overview. Empty = the deterministic
// default sort (active first, explicit before auto, by recency); once the user
// drags a project their order wins (orderByIds surfaces new projects on top).
export const $sidebarProjectOrderIds = persistentAtom(
  SIDEBAR_PROJECT_ORDER_STORAGE_KEY,
  [] as string[],
  Codecs.stringArray
)
// Explicit open/collapse state for sidebar workspace nodes AND review file-tree
// folders, keyed by stable node id (repo root / worktree path / `review:<path>`).
// A stored value is the user's EXPLICIT choice (true = open, false = collapsed);
// an absent id falls back to the caller's `defaultOpen`.
//
// We store the RESOLVED boolean, NOT an XOR against the default (the old
// `workspaceCollapsed` set did the latter). The XOR was buggy for any node
// whose default *flips*: a worktree lane defaults collapsed while empty and
// open once it holds a session, so an explicit expand of an empty lane silently
// re-read as a "collapse" the moment the lane gained a row — collapsing the very
// lane the user had just opened to work in. An absolute value survives that flip.
export const $sidebarWorkspaceNodeOpen = persistentAtom<Record<string, boolean>>(
  SIDEBAR_WORKSPACE_NODE_OPEN_STORAGE_KEY,
  migrateWorkspaceCollapsedIds(),
  Codecs.json<Record<string, boolean>>(raw => {
    if (!raw || typeof raw !== 'object' || Array.isArray(raw)) {
      return {}
    }

    return Object.fromEntries(
      Object.entries(raw).filter((entry): entry is [string, boolean] => typeof entry[1] === 'boolean')
    )
  })
)

// One-time migration off the old XOR `workspaceCollapsed` string[]. Every id in
// it was a deviation from a DEFAULT-OPEN node (repos + file-tree folders, whose
// default never flips), so it maps cleanly to `collapsed` (false). The rare
// empty-worktree-lane "expand" record maps to `false` too, which just returns
// that lane to its default-collapsed state — self-healing, not a regression.
function migrateWorkspaceCollapsedIds(): Record<string, boolean> {
  if (readKey(SIDEBAR_WORKSPACE_NODE_OPEN_STORAGE_KEY) !== null) {
    return {}
  }

  const raw = readKey(SIDEBAR_WORKSPACE_COLLAPSED_STORAGE_KEY)

  if (raw === null) {
    return {}
  }

  try {
    const ids = JSON.parse(raw) as unknown

    if (!Array.isArray(ids)) {
      return {}
    }

    return Object.fromEntries(
      ids.filter((id): id is string => typeof id === 'string' && id.length > 0).map(id => [id, false])
    )
  } catch {
    return {}
  }
}

// Auto-derived (git-repo) projects the user has dismissed ("deleted") from the
// overview. Keyed by repo-root path; persisted so they stay hidden. Explicit
// projects are deleted for real instead — this only declutters the auto tier.
export const $dismissedAutoProjectIds = persistentAtom(
  SIDEBAR_DISMISSED_AUTO_PROJECTS_STORAGE_KEY,
  [] as string[],
  Codecs.stringArray
)
// Worktree rows removed from the UI after a `git worktree remove`. The on-disk
// dir is gone but historical sessions still reference its path, so we hide the
// row by id (worktree path) to keep "remove" feeling real.
export const $dismissedWorktreeIds = persistentAtom(
  SIDEBAR_DISMISSED_WORKTREES_STORAGE_KEY,
  [] as string[],
  Codecs.stringArray
)
// Only successful git removals may reappear on discovery. Explicit hides,
// including legacy dismissals without provenance, remain hidden.
export const $removedWorktreeIds = persistentAtom('hermes.desktop.removedWorktrees', [] as string[], Codecs.stringArray)
export const $sidebarPinsOpen = atom(true)
export const $sidebarRecentsOpen = atom(true)
// Cron-job sessions live in their own section below recents, collapsed by
// default (it only renders at all when cron sessions exist) so the
// scheduler's `[IMPORTANT: …]` first-message previews don't spam recents.
export const $sidebarCronOpen = persistentAtom(SIDEBAR_CRON_OPEN_STORAGE_KEY, false, Codecs.bool)
// Messaging platform sections collapse by default (they can be numerous and
// tall). We persist the ids the user has *explicitly expanded*, so the default
// stays collapsed unless they've opened a platform before.
export const $sidebarMessagingOpenIds = persistentAtom(
  SIDEBAR_MESSAGING_OPEN_STORAGE_KEY,
  [] as string[],
  Codecs.stringArray
)
// The Project-grouping flag, per scope like the grouping atoms below it: one
// global bool here meant picking Project inside a workspace also flipped the
// all-profiles view into the project tree (and leaving it there wiped the
// workspace's choice) — the "sidebar forgets my grouping every time I switch
// workspaces" bug. The flat key keeps its historical name so an existing
// choice survives the update.
const $sidebarFlatAgentsGrouped = persistentAtom(SIDEBAR_AGENTS_GROUPED_STORAGE_KEY, false, Codecs.bool)

const $sidebarAllProfilesAgentsGrouped = persistentAtom(
  SIDEBAR_ALL_PROFILES_AGENTS_GROUPED_STORAGE_KEY,
  false,
  Codecs.bool
)

/** Whether the CURRENT scope shows the project tree (reads the scope's own
 *  flag, so each workspace and the all-profiles view remember it separately). */
export const $sidebarAgentsGrouped: ReadableAtom<boolean> = computed(
  [$showAllProfiles, $sidebarFlatAgentsGrouped, $sidebarAllProfilesAgentsGrouped],
  (showAll, flat, allProfiles) => (showAll ? allProfiles : flat)
)

/** How the recents list is divided. `date` is the sidebar's long-standing
 *  default (Today / Yesterday / Last week dividers). `profile` only means
 *  anything while the sidebar is showing every profile at once. */
export const SIDEBAR_GROUPING_ORDER = ['date', 'project', 'status', 'profile'] as const
/** Derived from the order so a new grouping cannot exist without a slot in the
 *  filter menu and the `view.cycleSidebarGrouping` keybind, which both walk it. */
export type SidebarGrouping = (typeof SIDEBAR_GROUPING_ORDER)[number]
/** What ranks rows within whatever grouping is active. */
export type SidebarOrdering = 'created' | 'manual' | 'status' | 'tokens' | 'updated'
/** The sort keys the menu offers; `manual` is entered by dragging, not picked. */
export type SidebarSortKey = Exclude<SidebarOrdering, 'manual'>
/** Optional per-row metadata the user can switch on. `preview` is card-only:
 *  the one-line row has nowhere to put a second line. */
export type SidebarRowMeta = 'pr' | 'preview' | 'profile' | 'tokens' | 'updated'

function oneOf<T extends string>(values: readonly T[], fallback: T): Codec<T> {
  return {
    decode: raw => (values.includes(raw as T) ? (raw as T) : fallback),
    encode: value => value
  }
}

/** Drops values this version no longer offers. A saved list holding nothing else reads as
 *  `retired` (the default view), while a list the user emptied stays empty. */
function listOf<T extends string>(values: readonly T[], retired: T[] = []): Codec<T[]> {
  return {
    decode: raw => {
      const saved = Codecs.stringArray.decode(raw)
      const known = saved.filter((item): item is T => values.includes(item as T))

      return saved.length > 0 && known.length === 0 ? retired : known
    },
    encode: value => Codecs.stringArray.encode(value)
  }
}

const ROW_META: readonly SidebarRowMeta[] = ['pr', 'preview', 'profile', 'tokens', 'updated']
const STATUS_FILTERS: readonly SessionStatusBucket[] = ['needs-input', 'working', 'unread', 'draft', 'idle']
const PR_FILTERS: readonly PullRequestBucket[] = ['open', 'draft', 'merged', 'closed', 'none']
export const SIDEBAR_SORT_KEYS: readonly SidebarSortKey[] = ['updated', 'created', 'status', 'tokens']

// `project` deliberately does NOT live here. Entering a project from ⌘K, the
// projects store, or a repo scan flips $sidebarAgentsGrouped directly, so that
// atom stays the single authority for the project view and this one only holds
// the grouping to fall back to when the user leaves it.
const $sidebarFlatGrouping = persistentAtom<SidebarGrouping>(
  SIDEBAR_GROUPING_STORAGE_KEY,
  'date',
  oneOf(['date', 'status'], 'date')
)

// All-profiles keeps its own grouping: `profile` only means anything there, and
// a shared atom would either drag it into a scope where it means nothing or
// reset the choice every time the user flips the rail. Both scopes still ship
// by day — grouping by owner is something you go and pick.
const $sidebarAllProfilesGrouping = persistentAtom<SidebarGrouping>(
  SIDEBAR_ALL_PROFILES_GROUPING_STORAGE_KEY,
  'date',
  oneOf(['date', 'profile', 'status'], 'date')
)

// The sidebar as it ships. Declared once so the atoms below, "Reset to
// defaults" and the "has this view been customized?" check can't drift apart —
// they used to inline the same literals in three places.
const SIDEBAR_DEFAULT_GROUPING: SidebarGrouping = 'date'
const SIDEBAR_DEFAULT_ORDERING: SidebarOrdering = 'updated'
const SIDEBAR_DEFAULT_ROW_META: SidebarRowMeta[] = ['preview', 'updated']

const $sidebarSortKey = persistentAtom<SidebarSortKey>(
  SIDEBAR_SORT_KEY_STORAGE_KEY,
  'updated',
  oneOf(SIDEBAR_SORT_KEYS, 'updated')
)

// Simple mode rests the rows on what was said and when, without touching
// this preference.
const $sidebarRowMetaPref = persistentAtom<SidebarRowMeta[]>(
  SIDEBAR_ROW_META_STORAGE_KEY,
  SIDEBAR_DEFAULT_ROW_META,
  listOf(ROW_META, SIDEBAR_DEFAULT_ROW_META)
)

export const $sidebarRowMeta = modeBound('sidebarRowMeta', $sidebarRowMetaPref, meta => $sidebarRowMetaPref.set(meta))

/** Inbox style: render the flat list's session rows as three-line cards
 *  (project · age / title / model · size) instead of the one-line row. A
 *  RENDER variant, deliberately not a grouping — it composes with whichever
 *  grouping is active. Off by default; dense tree surfaces never use it. */
export const $sidebarCardRows = persistentAtom(SIDEBAR_CARD_ROWS_STORAGE_KEY, false, Codecs.bool)

/** Project overview: two complete recency groups instead of three preview rows. */
export const $sidebarShowAllSessions = persistentAtom(SIDEBAR_SHOW_ALL_SESSIONS_STORAGE_KEY, false, Codecs.bool)

export function setSidebarShowAllSessions(on: boolean) {
  $sidebarShowAllSessions.set(on)
}

export function setSidebarCardRows(on: boolean) {
  $sidebarCardRows.set(on)
}

/** Order-insensitive: the menu appends in click order, so ['tokens','updated']
 *  and ['updated','tokens'] are the same view. */
function sameRowMeta(a: SidebarRowMeta[], b: SidebarRowMeta[]): boolean {
  return a.length === b.length && a.every(id => b.includes(id))
}

// Archived sessions are a separate backend query (`archived: 'only'`), so this
// flag both filters the list and drives the fetch.
export const $sidebarShowArchived = persistentAtom(SIDEBAR_SHOW_ARCHIVED_STORAGE_KEY, false, Codecs.bool)

// Hides external messaging-app conversations from the Chats sidebar without
// archiving, changing unread state, or disconnecting any platform (HADESK-611).
export const $sidebarHideMessaging = persistentAtom(SIDEBAR_HIDE_MESSAGING_STORAGE_KEY, false, Codecs.bool)

export const $sidebarStatusFilter = persistentAtom<SessionStatusBucket[]>(
  SIDEBAR_STATUS_FILTER_STORAGE_KEY,
  [],
  listOf(STATUS_FILTERS)
)

// Project ids as `liveSessionProjectId` reports them: an explicit project's id,
// or a repo root path for an auto-promoted one.
export const $sidebarProjectFilter = persistentAtom(
  SIDEBAR_PROJECT_FILTER_STORAGE_KEY,
  [] as string[],
  Codecs.stringArray
)

// Profile names, as `normalizeProfileKey` reports them. Only bites while the
// sidebar is showing every profile — scoped to one, the scope is the filter.
export const $sidebarProfileFilter = persistentAtom(
  SIDEBAR_PROFILE_FILTER_STORAGE_KEY,
  [] as string[],
  Codecs.stringArray
)

// Whether a session's branch has a PR, and in what state. Fetched per repo via
// `gh` (see store/pull-requests), so this is empty on backends without a local
// checkout — the menu hides the submenu rather than offering a dead filter.
export const $sidebarPrFilter = persistentAtom<PullRequestBucket[]>(
  SIDEBAR_PR_FILTER_STORAGE_KEY,
  [],
  listOf(PR_FILTERS)
)

export const $sidebarGrouping: ReadableAtom<SidebarGrouping> = computed(
  [$sidebarAgentsGrouped, $sidebarFlatGrouping, $sidebarAllProfilesGrouping, $showAllProfiles],
  (grouped, flat, allProfiles, showAll) => (grouped ? 'project' : showAll ? allProfiles : flat)
)

// A hand-dragged order outranks any sort key — dragging IS how you pick manual,
// so the menu reflects that rather than offering a fourth way to say it.
export const $sidebarOrdering: ReadableAtom<SidebarOrdering> = computed(
  [$sidebarSessionOrderManual, $sidebarSortKey],
  (manual, key) => (manual ? 'manual' : key)
)

export type SidebarFilterKind = 'archived' | 'pr' | 'profile' | 'project' | 'status'

/** Which filter dimensions currently hide rows — empty-state copy names these. */
export function sidebarActiveFilterKinds(
  statuses: readonly unknown[],
  projects: readonly unknown[],
  profiles: readonly unknown[],
  prs: readonly unknown[],
  archived: boolean
): SidebarFilterKind[] {
  const kinds: SidebarFilterKind[] = []

  if (statuses.length > 0) {
    kinds.push('status')
  }

  if (projects.length > 0) {
    kinds.push('project')
  }

  if (profiles.length > 0) {
    kinds.push('profile')
  }

  if (prs.length > 0) {
    kinds.push('pr')
  }

  if (archived) {
    kinds.push('archived')
  }

  return kinds
}

/** Selected values across every filter dimension (archived counts as one). */
export function sidebarActiveFilterCount(
  statuses: readonly unknown[],
  projects: readonly unknown[],
  profiles: readonly unknown[],
  prs: readonly unknown[],
  archived: boolean
): number {
  return statuses.length + projects.length + profiles.length + prs.length + (archived ? 1 : 0)
}

export const $sidebarFiltersActive: ReadableAtom<boolean> = computed(
  [$sidebarStatusFilter, $sidebarProjectFilter, $sidebarProfileFilter, $sidebarPrFilter, $sidebarShowArchived],
  (statuses, projects, profiles, prs, archived) =>
    sidebarActiveFilterCount(statuses, projects, profiles, prs, archived) > 0
)

export const $sidebarActiveFilterKinds: ReadableAtom<SidebarFilterKind[]> = computed(
  [$sidebarStatusFilter, $sidebarProjectFilter, $sidebarProfileFilter, $sidebarPrFilter, $sidebarShowArchived],
  sidebarActiveFilterKinds
)

export const $sidebarActiveFilterCount: ReadableAtom<number> = computed(
  [$sidebarStatusFilter, $sidebarProjectFilter, $sidebarProfileFilter, $sidebarPrFilter, $sidebarShowArchived],
  sidebarActiveFilterCount
)

/** Anything at all moved off the shipped view — what makes a reset worth
 *  offering. Broader than `$sidebarFiltersActive`, which only knows about what
 *  hides rows, not about how they're grouped, sorted or labelled. */
export const $sidebarViewCustomized: ReadableAtom<boolean> = computed(
  [
    $sidebarGrouping,
    $sidebarOrdering,
    $sidebarRowMeta,
    $sidebarCardRows,
    $sidebarShowAllSessions,
    $sidebarFiltersActive
  ],
  (grouping, ordering, rowMeta, cardRows, showAllSessions, filtersActive) =>
    grouping !== SIDEBAR_DEFAULT_GROUPING ||
    ordering !== SIDEBAR_DEFAULT_ORDERING ||
    !sameRowMeta(rowMeta, SIDEBAR_DEFAULT_ROW_META) ||
    cardRows ||
    showAllSessions ||
    filtersActive
)

// When true, the sessions sidebar moves to the right and the file browser +
// preview rail move to the left — a mirror of the default layout.
export const $panesFlipped = modeLayout.atom(LAYOUT_KEYS.flipped, () => false, Codecs.bool)
export const $isSidebarResizing = atom(false)

/** The window a fresh list starts from: one page, or as deep as the agent lists the user left
 *  open with Show more / Load more need. */
function startingSessionsLimit(): number {
  const windows = Object.values($portalAgentChatExpansion.get()).map(entry => entry.window)

  return Math.min(SIDEBAR_SESSIONS_MAX_WINDOW, Math.max(SIDEBAR_SESSIONS_PAGE_SIZE, ...windows))
}

export const $sessionsLimit = atom(startingSessionsLimit())

// Live date/status divider ids (`list-group:yesterday`, …) currently in the
// recents list. Not persisted — the open/closed choice lives on
// `$sidebarWorkspaceNodeOpen`; this just names what's on screen so "Collapse
// all" can fold every labelled bucket, including ones never toggled.
export const $sidebarListGroupIds = atom<string[]>([])

// Date/status dividers share `$sidebarWorkspaceNodeOpen` under this prefix so
// they don't collide with repo paths.
export function listGroupNodeId(key: string): string {
  return `list-group:${key}`
}

// Resolve a node's open state against its default (absent = follow default).
export function workspaceNodeOpen(id: string, defaultOpen = true): boolean {
  return $sidebarWorkspaceNodeOpen.get()[id] ?? defaultOpen
}

// Force a node open/collapsed. Stable across a default flip — used by "+ new
// session" to reveal the lane it targets and keep it open once it's populated.
export function setWorkspaceNodeOpen(id: string, open: boolean): void {
  const current = $sidebarWorkspaceNodeOpen.get()

  if (current[id] === open) {
    return
  }

  $sidebarWorkspaceNodeOpen.set({ ...current, [id]: open })
}

// Toggle a repo/worktree/file-tree node relative to its current resolved state.
export function toggleWorkspaceNodeCollapsed(id: string, defaultOpen = true): void {
  setWorkspaceNodeOpen(id, !workspaceNodeOpen(id, defaultOpen))
}

// Fold a whole level shut (or open) in one write — the sidebar's "Collapse all"
// over the project rows. Their lanes keep their own state underneath, so
// re-opening a project shows it as the user left it.
export function setWorkspaceNodesOpen(ids: readonly string[], open: boolean): void {
  $sidebarWorkspaceNodeOpen.set({
    ...$sidebarWorkspaceNodeOpen.get(),
    ...Object.fromEntries(ids.map(id => [id, open]))
  })
}

// Dismiss ("delete") an auto-derived project from the overview.
export function dismissAutoProject(id: string): void {
  const current = $dismissedAutoProjectIds.get()

  if (!current.includes(id)) {
    $dismissedAutoProjectIds.set([...current, id])
  }
}

// Auto projects dismissed from the overview stay out of every surface that
// lists projects (sidebar + ⌘K). Explicit rows never match.
export function filterVisibleProjects<T extends { id: string; isAuto?: boolean }>(
  projects: readonly T[],
  dismissedIds: readonly string[] = $dismissedAutoProjectIds.get()
): T[] {
  if (!dismissedIds.length) {
    return projects as T[]
  }

  const dismissed = new Set(dismissedIds)

  return projects.filter(project => !(project.isAuto && dismissed.has(project.id)))
}

// Reverse a dismiss: un-hide an auto-derived project so its row returns to the
// overview. Powers the "Undo" affordance on the hide toast (accidental hides
// were otherwise irreversible — there is no other restore control). Idempotent
// when the id isn't currently dismissed.
export function restoreAutoProject(id: string): void {
  const current = $dismissedAutoProjectIds.get()

  if (current.includes(id)) {
    $dismissedAutoProjectIds.set(current.filter(projectId => projectId !== id))
  }
}

/** The hide/remove key for a linked lane. Another gateway's lane is keyed by that gateway and profile
 *  too: a local lane at the same path is a different checkout, and hiding one must not hide the other. */
export function worktreeDismissalId(id: string, owner?: { connectionId: string; profile: string }): string {
  return owner ? JSON.stringify(['gateway-lane', owner.connectionId, owner.profile, id]) : id
}

export function dismissWorktree(id: string, { removed = false }: { removed?: boolean } = {}): void {
  const removedIds = $removedWorktreeIds.get().filter(worktreeId => worktreeId !== id)
  $removedWorktreeIds.set(removed ? [...removedIds, id] : removedIds)
  const current = $dismissedWorktreeIds.get()

  if (!current.includes(id)) {
    $dismissedWorktreeIds.set([...current, id])
  }
}

// A hidden worktree becomes visible again as soon as the user explicitly starts
// or opens work there (for example, selecting an already-checked-out branch).
export function restoreWorktree(id: string): void {
  $removedWorktreeIds.set($removedWorktreeIds.get().filter(worktreeId => worktreeId !== id))
  const current = $dismissedWorktreeIds.get()

  if (current.includes(id)) {
    $dismissedWorktreeIds.set(current.filter(worktreeId => worktreeId !== id))
  }
}

export function setSidebarWidth(width: number) {
  const bounded = Math.min(SIDEBAR_MAX_WIDTH, Math.max(SIDEBAR_DEFAULT_WIDTH, width))
  setPaneWidthOverride(CHAT_SIDEBAR_PANE_ID, bounded)
}

// Below the collapse breakpoint a collapsible rail leaves the grid and lives as
// a hover/pin overlay, so open/toggle must route through the reveal event — the
// docked `open` flag renders a 0px track invisibly. Centralised here so every
// caller (titlebar, keybinds, session-search, reveal-file) inherits it instead
// of re-deriving the narrow branch. Returns true when it handled the intent.
function revealNarrowPane(id: string, mode: 'close' | 'open' | 'toggle'): boolean {
  if (typeof window === 'undefined' || !isNarrowViewport()) {
    return false
  }

  togglePaneReveal(id, mode)

  return true
}

// An edge belongs to the pane that sits on it: the flip (⌘\ / a mirrored
// layout) puts the sessions sidebar on the right, and ⌘B keeps meaning the
// sidebar, ⌘J the file tree — never "whatever is on the left".
export const sidebarSide = (): TreeSide => ($panesFlipped.get() ? 'right' : 'left')
export const fileBrowserSide = (): TreeSide => ($panesFlipped.get() ? 'left' : 'right')

export function setSidebarOpen(open: boolean) {
  setPaneOpen(CHAT_SIDEBAR_PANE_ID, open)
  setTreeSideCollapsed(sidebarSide(), !open)

  if (open) {
    restoreMinimizedTreeSide(sidebarSide())
    restoreHiddenTreeSideTabs(sidebarSide())
  }

  revealNarrowPane(CHAT_SIDEBAR_PANE_ID, open ? 'open' : 'close')
}

export function toggleSidebarOpen() {
  if (!revealNarrowPane(CHAT_SIDEBAR_PANE_ID, 'toggle')) {
    const open = restoreMinimizedTreeSide(sidebarSide()) || !$sidebarOpen.get()
    setPaneOpen(CHAT_SIDEBAR_PANE_ID, open)
    setTreeSideCollapsed(sidebarSide(), !open)
  }
}

// POSITIONAL left-side toggle — the mirror of toggleRightSide below. ⌘B and the
// left titlebar button mean "the sessions sidebar" (pane-bound, above) — but
// the titlebar's POSITIONAL contract (see titlebar-controls.tsx) says the left
// button folds everything physically left of main. After ⌘\ the sidebar sits
// right and the file tree left, so the pane-bound button folds the wrong
// column; resolve the target from the TREE instead, exactly like the right
// side: the outermost root-row column left of main, then fold/unfold it
// through the tree's zone minimize (round-trips like the zone chevron).
export function toggleLeftSide() {
  if (revealNarrowPane(CHAT_SIDEBAR_PANE_ID, 'toggle')) {
    return
  }

  const group = leftSideGroup()

  if (!group) {
    // No foldable column on the left: fall back to the semantic sidebar
    // branch, never the right side.
    toggleSidebarOpen()

    return
  }

  if (leftSideShown(group)) {
    setTreeGroupMinimized(group.id, true)

    return
  }

  // Hidden — minimized, or its side collapsed by the side's owner (the files
  // toggle when flipped, or the sidebar). Reopen through that owner so the
  // store the titlebar reads agrees, then restore the zone like its
  // rail/chevron does.
  const pane = group.active ?? group.panes[0]
  const side = paneRootSide(pane)

  if (side && $collapsedTreeSides.get().has(side)) {
    const openSide = side === sidebarSide() ? setSidebarOpen : setFileBrowserOpen

    openSide(true)
  }

  restoreTreePane(pane)
}

/** ⌘-positional-left's dispatch gate: something foldable lives left of main. */
export function layoutHasLeftSide(): boolean {
  return leftSideGroup() !== null || layoutHasRootSide('left')
}

export function toggleFileBrowserOpen() {
  if (revealNarrowPane(FILE_BROWSER_PANE_ID, 'toggle')) {
    return
  }

  const open = restoreMinimizedTreeSide(fileBrowserSide()) || !$fileBrowserOpen.get()
  $fileBrowserOpen.set(open)
  setTreeSideCollapsed(fileBrowserSide(), !open)
  trackArea('file_pane', open)
}

export function setFileBrowserOpen(open: boolean) {
  $fileBrowserOpen.set(open)
  setTreeSideCollapsed(fileBrowserSide(), !open)

  // The tree knows the pane as 'files'; FILE_BROWSER_PANE_ID keys its size.
  if (open && !showsInSheet('files')) {
    restoreMinimizedTreeSide(fileBrowserSide())
    restoreHiddenTreeSideTabs(fileBrowserSide())
  }

  revealNarrowPane(FILE_BROWSER_PANE_ID, open ? 'open' : 'close')
}

// POSITIONAL right-side toggle. The titlebar button and ⌘J promise
// "everything on your physical right" — but preview tiles (the Browser) dock
// beside main with placement 'main', so the SEMANTIC side derivation never
// classifies their column as a side column, and the pane-bound toggle (files)
// presses a pane that may have been dragged into the left stack. Resolve the
// target from the TREE instead: the outermost root-row column right of main,
// whatever panes live there — then fold/unfold it through the tree's own zone
// minimize, which keeps its tab on a persistent rail so the toggle round-trips
// exactly like the zone chevron.
export function toggleRightSide() {
  if (revealNarrowPane(FILE_BROWSER_PANE_ID, 'toggle')) {
    return
  }

  const group = rightSideGroup()

  if (!group) {
    // No foldable column on the right (terminal-on-bottom, a nested right
    // split): fall back to the semantic side collapse, never the left side.
    toggleFileBrowserOpen()

    return
  }

  if (rightSideShown(group)) {
    setTreeGroupMinimized(group.id, true)

    return
  }

  // Hidden — minimized, or its side collapsed by the side's owner (the files
  // toggle, or the sidebar when flipped). Reopen through that owner so the
  // store the titlebar reads agrees (revealTreePane deliberately never writes
  // it), then restore the zone like its rail/chevron does.
  const pane = group.active ?? group.panes[0]
  const side = paneRootSide(pane)

  if (side && $collapsedTreeSides.get().has(side)) {
    const openSide = side === sidebarSide() ? setSidebarOpen : setFileBrowserOpen

    openSide(true)
  }

  restoreTreePane(pane)
}

// ⌘J's dispatch gate, from the same resolution the toggle mutates through
// (plus the semantic right side it falls back to). False only when nothing
// lives on the right, so ⌘J can fall to the terminal instead.
export function layoutHasRightSide(): boolean {
  return rightSideGroup() !== null || layoutHasRootSide('right')
}

// The POSITIONAL right side, derived from the live tree: the outermost
// root-row column, when it is a leaf group physically right of main. Unlike
// the semantic `paneRootSide` (which sees only placement-tagged side panes),
// this ALSO catches a preview-tile column (the Browser): its panes register
// `placement: 'main'`, so the semantic walk classifies their zone as main.
// Null when main is outermost (never reach past it into the left side) or the
// right is a nested split (folding one inner zone would strand the rest) —
// callers fall back to the semantic side collapse there.
function rightSideGroup(): GroupNode | null {
  const row = rootRow()
  const edge = row?.children.at(-1)

  if (!row || edge?.type !== 'group' || edge.panes.some(isMainSurface)) {
    return null
  }

  return row.children.some(child => allPaneIds(child).some(isMainSurface)) ? edge : null
}

// The POSITIONAL left side, derived from the live tree — the mirror of
// rightSideGroup: the outermost root-row column, when it is a leaf group
// physically LEFT of main. Catches the same "dragged/preview column" cases the
// right walk does (here: the file tree after a ⌘\ flip). Null when main is
// leftmost or the left is a nested split — callers fall back to the semantic
// sidebar toggle.
function leftSideGroup(): GroupNode | null {
  const row = rootRow()
  const edge = row?.children.at(0)

  if (!row || edge?.type !== 'group' || edge.panes.some(isMainSurface)) {
    return null
  }

  return row.children.some(child => allPaneIds(child).some(isMainSurface)) ? edge : null
}

// Shown-state for the positional left column, same shape as rightSideShown.
function leftSideShown(group: GroupNode): boolean {
  const side = paneRootSide(allPaneIds(group)[0])

  return !group.minimized && !(side && $collapsedTreeSides.get().has(side)) && shownPanesInGroup(group).length > 0
}

// The positional LEFT edge's open state, for the titlebar button. Falls back
// to the semantic sidebar flag whenever no leaf column lives left of main
// (nested split, main leftmost) — the same fallback toggleLeftSide presses.
export const $leftSideOpen: ReadableAtom<boolean> = computed(
  [$layoutTree, $collapsedTreeSides, $hiddenTreePanes, $routeCollapsedPanes, $sidebarOpen],
  () => {
    const group = leftSideGroup()

    return group ? leftSideShown(group) : $sidebarOpen.get()
  }
)

// Is the zone actually on screen? `minimized` alone isn't the whole state: a
// side collapse or chrome-hidden panes take it off screen un-minimized.
function rightSideShown(group: GroupNode): boolean {
  const side = paneRootSide(allPaneIds(group)[0])

  return !group.minimized && !(side && $collapsedTreeSides.get().has(side)) && shownPanesInGroup(group).length > 0
}

// Is `paneId` a main surface (the workspace or a session/route tile)? Those
// mark THE main column; preview tiles share `placement: 'main'` with them but
// are docked side surfaces, which is exactly why the positional walk exists.
function isMainSurface(paneId: string): boolean {
  return paneId === 'workspace' || paneId.startsWith('session-tile:') || paneId.startsWith('route-tile:')
}

// "Reveal this file in the file-browser tree" — an absolute path the tree
// subscribes to, expanding ancestor folders and selecting/scrolling to it. Reset
// to null by the tree once consumed.
export const $revealInTreeRequest = atom<null | string>(null)

export function revealFileInTree(path: string): void {
  setFileBrowserOpen(true)
  $revealInTreeRequest.set(path)
}

// Hotkey → focus the sessions search field. Opens the sidebar first, then lets
// the field (which only mounts when the sidebar is open) subscribe + focus.
export const SESSION_SEARCH_FOCUS_EVENT = 'hermes:focus-session-search'

export function requestSessionSearchFocus() {
  openForTyping(() => setSidebarOpen(true))
  openForTyping(() => window.dispatchEvent(new CustomEvent(SESSION_SEARCH_FOCUS_EVENT)))
}

export function togglePanesFlipped() {
  $panesFlipped.set(!$panesFlipped.get())
}

export function selectRightRailTab(id: RightRailTabId | null) {
  $rightRailActiveTabId.set(id)
}

export function setSidebarPinsOpen(open: boolean) {
  $sidebarPinsOpen.set(open)
}

export function setSidebarRecentsOpen(open: boolean) {
  $sidebarRecentsOpen.set(open)
}

export function setSidebarCronOpen(open: boolean) {
  $sidebarCronOpen.set(open)
}

export function toggleSidebarMessagingOpen(sourceId: string) {
  const current = $sidebarMessagingOpenIds.get()

  $sidebarMessagingOpenIds.set(
    current.includes(sourceId) ? current.filter(id => id !== sourceId) : [...current, sourceId]
  )
}

export function setSidebarAgentsGrouped(grouped: boolean) {
  // Write the flag the current scope reads — see $sidebarAgentsGrouped.
  ;($showAllProfiles.get() ? $sidebarAllProfilesAgentsGrouped : $sidebarFlatAgentsGrouped).set(grouped)
}

export function setSidebarGrouping(grouping: SidebarGrouping) {
  // Grouping by owner is a request to see every owner, so it turns the
  // all-profiles view on rather than drawing one group around one profile —
  // and every write that follows must target that scope, not the one we were
  // in when the click landed. (The flat scope's atom can't hold 'profile'.)
  if (grouping === 'profile') {
    setShowAllProfiles(true)
    $sidebarAllProfilesAgentsGrouped.set(false)
    $sidebarAllProfilesGrouping.set(grouping)

    return
  }

  setSidebarAgentsGrouped(grouping === 'project')

  if (grouping === 'project') {
    return
  }

  if ($showAllProfiles.get()) {
    $sidebarAllProfilesGrouping.set(grouping)

    return
  }

  $sidebarFlatGrouping.set(grouping)
}

export function cycleSidebarGrouping() {
  const currentIndex = SIDEBAR_GROUPING_ORDER.indexOf($sidebarGrouping.get())

  setSidebarGrouping(SIDEBAR_GROUPING_ORDER[(currentIndex + 1) % SIDEBAR_GROUPING_ORDER.length])
}

export function setSidebarOrdering(ordering: SidebarOrdering) {
  if (ordering === 'manual') {
    setSidebarSessionOrderManual(true)

    return
  }

  // Picking a sort key is the only way back out of a hand-dragged order, so it
  // has to drop the saved sequence as well as the flag.
  setSidebarSessionOrderManual(false)
  setSidebarSessionOrderIds([])
  $sidebarSortKey.set(ordering)
}

export function setSidebarShowArchived(show: boolean) {
  $sidebarShowArchived.set(show)
}

export function setSidebarHideMessaging(hide: boolean) {
  $sidebarHideMessaging.set(hide)
}

function toggleIn<T extends string>($atom: WritableAtom<T[]>, value: T) {
  const current = $atom.get()

  $atom.set(current.includes(value) ? current.filter(item => item !== value) : [...current, value])
}

export function toggleSidebarRowMeta(meta: SidebarRowMeta) {
  toggleIn($sidebarRowMeta, meta)
}

export function toggleSidebarStatusFilter(status: SessionStatusBucket) {
  toggleIn($sidebarStatusFilter, status)
}

export function toggleSidebarProjectFilter(projectId: string) {
  toggleIn($sidebarProjectFilter, projectId)
}

export function toggleSidebarProfileFilter(profile: string) {
  toggleIn($sidebarProfileFilter, profile)
}

export function toggleSidebarPrFilter(bucket: PullRequestBucket) {
  toggleIn($sidebarPrFilter, bucket)
}

/** Drop only what hides rows. Grouping, ordering, row metadata, and inbox
 *  style stay put — those are view preferences, not filters. */
export function clearSidebarFilters() {
  $sidebarStatusFilter.set([])
  $sidebarProjectFilter.set([])
  $sidebarProfileFilter.set([])
  $sidebarPrFilter.set([])
  $sidebarShowArchived.set(false)
  $sidebarHideMessaging.set(false)
}

/** Every knob the filter menu owns, back to the sidebar as it ships. Ordering
 *  goes through its setter so a hand-dragged sequence is dropped along with it. */
export function resetSidebarView() {
  setSidebarGrouping(SIDEBAR_DEFAULT_GROUPING)
  // Both scopes, not just the one on screen: each keeps its own grouping (and
  // its own Project flag), so a reset that left the other customized would
  // hand it back on the next flip.
  $sidebarFlatGrouping.set(SIDEBAR_DEFAULT_GROUPING)
  $sidebarAllProfilesGrouping.set(SIDEBAR_DEFAULT_GROUPING)
  $sidebarFlatAgentsGrouped.set(false)
  $sidebarAllProfilesAgentsGrouped.set(false)
  setSidebarOrdering(SIDEBAR_DEFAULT_ORDERING)
  $sidebarRowMeta.set(SIDEBAR_DEFAULT_ROW_META)
  $sidebarCardRows.set(false)
  $sidebarShowAllSessions.set(false)
  clearSidebarFilters()
}

/** Whether anything on screen needs PR data — the gate on shelling out to
 *  `gh`. Nobody pays for a network call per repo to render a view that would
 *  not show a PR anywhere. */
export const $sidebarPrDataWanted: ReadableAtom<boolean> = computed(
  [$sidebarRowMeta, $sidebarPrFilter],
  (rowMeta, prFilter) => rowMeta.includes('pr') || prFilter.length > 0
)

// Write an order list only when it actually changed, so an identical drag
// result keeps the same array reference and subscribers don't churn.
function setOrderIds($atom: WritableAtom<string[]>, ids: string[]) {
  if (!arraysEqual($atom.get(), ids)) {
    $atom.set(ids)
  }
}

export function setSidebarSessionOrderIds(ids: string[]) {
  setOrderIds($sidebarSessionOrderIds, ids)
}

export function setSidebarSessionOrderManual(manual: boolean) {
  if ($sidebarSessionOrderManual.get() !== manual) {
    $sidebarSessionOrderManual.set(manual)
  }
}

export function setSidebarWorkspaceOrderIds(ids: string[]) {
  setOrderIds($sidebarWorkspaceOrderIds, ids)
}

export function setSidebarWorkspaceParentOrderIds(ids: string[]) {
  setOrderIds($sidebarWorkspaceParentOrderIds, ids)
}

export function setSidebarProjectOrderIds(ids: string[]) {
  setOrderIds($sidebarProjectOrderIds, ids)
}

export function setSidebarResizing(resizing: boolean) {
  $isSidebarResizing.set(resizing)
}

/** The user pins a chat: the pin is their intent, kept until the gateway acknowledges it. */
export function pinSession(sessionId: string, index?: number) {
  const others = $pinnedSessionIds.get().filter(id => id !== sessionId)

  rememberPinnedOrder(others)
  placePinnedChat(sessionId, index === undefined ? undefined : inPinnedOrderIds(others)[index])
  insertPin(sessionId, index)
}

function insertPin(sessionId: string, index?: number) {
  const prev = $pinnedSessionIds.get()

  setOrderIds($pinnedSessionIds, insertUniqueId(prev, sessionId, index ?? prev.filter(id => id !== sessionId).length))
}

export function unpinSession(sessionId: string) {
  setOrderIds(
    $pinnedSessionIds,
    $pinnedSessionIds.get().filter(id => id !== sessionId)
  )
}

/** Pin `sessionId` here to match what the gateway already holds: no intent to send. */
export function adoptPinnedSession(sessionId: string, index?: number) {
  withoutPinIntent(() => insertPin(sessionId, index))
}

/** Unpin `sessionId` here to match the gateway, or because the chat is gone: no intent to send. */
export function dropPinnedSession(sessionId: string) {
  withoutPinIntent(() => unpinSession(sessionId))
}

/** Apply a new pinned order from a drag. `ids` holds the pins on screen, whatever machine they are on;
 *  this gateway's other pins get their slots first, so an unloaded one keeps its place. */
export function setPinnedSessionOrder(ids: string[]) {
  rememberPinnedOrder($pinnedSessionIds.get())
  arrangePinnedChats(ids)
}

export function bumpSessionsLimit(step: number = SIDEBAR_SESSIONS_PAGE_SIZE) {
  const safeStep = Math.max(1, Math.floor(step))
  $sessionsLimit.set($sessionsLimit.get() + safeStep)
}

/** Raise the window to at least `floor`, never shrinking it. Returns true when
 *  it moved, so the caller knows a refetch is worth it. */
export function raiseSessionsLimit(floor: number): boolean {
  if ($sessionsLimit.get() >= floor) {
    return false
  }

  $sessionsLimit.set(floor)

  return true
}

export function resetSessionsLimit() {
  $sessionsLimit.set(startingSessionsLimit())
}
