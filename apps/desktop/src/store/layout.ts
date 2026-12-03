import { atom, computed, type ReadableAtom, type WritableAtom } from 'nanostores'

import { togglePaneReveal } from '@/components/pane-shell'
import { allPaneIds, type GroupNode } from '@/components/pane-shell/tree/model'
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
import { type Codec, Codecs, persistentAtom } from '@/lib/persisted'
import { arraysEqual, insertUniqueId, readKey } from '@/lib/storage'
import { modeBound, modeLayout } from '@/store/interface-mode'

import { trackArea } from './desktop-metrics'
import { $paneStates, ensurePaneRegistered, setPaneOpen, setPaneWidthOverride } from './panes'
import { $showAllProfiles, normalizeProfileKey, setShowAllProfiles } from './profile'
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
// How deep the list reaches once a filter is on. A filter that only searches
// the loaded page answers the wrong question — "6 merged PRs" really meant "6
// among the last 50 rows" — so narrowing the view widens the window it reads.
export const SIDEBAR_FILTERED_PAGE_SIZE = 300

const SIDEBAR_PINNED_STORAGE_KEY = 'hermes.desktop.pinnedSessions'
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

// Pins and the manual session order are CONNECTION-scoped, not global: they
// are lists of session ids owned by one gateway's state.db, and multiple
// windows in this app can be connected to different gateways while sharing
// one localStorage area. A global key here is how one gateway's pins bleed
// into another window's sidebar (#77318). The local connection keeps the
// bare legacy key; remote connections get their own namespaced keys.
//
// The ID LIST stays gateway-wide (one union of every profile's pins), but each
// id now carries its OWNING profile alongside it: `sessions.pinned` lives in
// the owning profile's state.db, so a pin is a (profile, id) pair and the
// local list has to say which profile a pin belongs to. Without that, a pin
// made in profile A is still in the set while profile B is active, and the
// same-id row in B renders as pinned — and the unpin PATCH, routed to
// whatever profile resolves the id (or to the AMBIENT profile when no row
// resolves it), lands in the wrong db and the pin comes back.
//
// The owner map is NOT a per-profile localStorage copy (that is what made an
// unpin in A come back when the window rescopes to B): it is ONE map per
// gateway whose VALUES name a profile, so a profile switch reads the same
// authoritative record instead of a stale per-profile fragment.
export const $pinnedSessionIds = connectionScopedAtom(SIDEBAR_PINNED_STORAGE_KEY, [] as string[], Codecs.stringArray, {
  includeProfile: false
})

const SIDEBAR_PINNED_OWNERS_STORAGE_KEY = 'hermes.desktop.pinnedSessionOwners'
const SIDEBAR_UNPINNED_OWNERS_STORAGE_KEY = 'hermes.desktop.unpinnedSessionOwners'

const profileRecord = (raw: unknown): Record<string, string> => {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) {
    return {}
  }

  return Object.fromEntries(
    Object.entries(raw).filter((entry): entry is [string, string] => typeof entry[1] === 'string')
  )
}

const profileRecordList = (raw: unknown): Record<string, string[]> => {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) {
    return {}
  }

  return Object.fromEntries(
    Object.entries(raw)
      .filter((entry): entry is [string, unknown[]] => Array.isArray(entry[1]))
      .map(([id, profiles]) => [
        id,
        profiles.filter((profile): profile is string => typeof profile === 'string')
      ])
      .filter(([, profiles]) => profiles.length > 0)
  )
}

/**
 * Record the profile that owns a pinned id.
 *
 * The owner is stored NORMALIZED (`default` for a row that carries no
 * profile), so a comparison never has to know whether the row said
 * `'default'`, `''` or nothing. It is also what routes the durable write:
 * the unpin PATCH has to name the profile whose state.db holds the flag.
 */
export const $pinnedSessionOwners = connectionScopedAtom<Record<string, string>>(
  SIDEBAR_PINNED_OWNERS_STORAGE_KEY,
  {},
  Codecs.json<Record<string, string>>(profileRecord),
  { includeProfile: false }
)

/**
 * Profiles in which the user explicitly unpinned an id.
 *
 * A tombstone, so the pull pass cannot re-adopt a pin the user removed while
 * the durable write is still in flight (or never landed): the local set drops
 * the id and the pull refuses to put it back until the server reports the row
 * unpinned. Keyed by profile because the same id in another profile is a
 * different conversation.
 */
export const $unpinnedSessionProfiles = connectionScopedAtom<Record<string, string[]>>(
  SIDEBAR_UNPINNED_OWNERS_STORAGE_KEY,
  {},
  Codecs.json<Record<string, string[]>>(profileRecordList),
  { includeProfile: false }
)

/** The profile that owns a pinned id, or null when it is not known yet. */
export function pinOwnerProfile(sessionId: string): string | null {
  return $pinnedSessionOwners.get()[sessionId] ?? null
}

/**
 * Record the profile that owns a pinned id.
 *
 * The RAW profile string is stored (empty when the row carried none) so the
 * durable write keeps its current shape: a row with no profile still PATCHes
 * against the ambient request profile, exactly as before. Comparisons
 * normalize before they compare.
 */
export function setPinOwner(sessionId: string, profile: null | string | undefined): void {
  const key = (profile ?? '').trim()
  const owners = $pinnedSessionOwners.get()

  if (owners[sessionId] === key) {
    return
  }

  $pinnedSessionOwners.set({ ...owners, [sessionId]: key })
}

/**
 * Forget every pin's owner and every unpin tombstone.
 *
 * The maps are per-connection and PERSISTED, so a window that switches
 * profiles keeps them (that is the point). A test that starts from a clean
 * slate — or a user who wants the local pin bookkeeping rebuilt from the
 * server — clears them here; the next pull re-derives the owners from the
 * rows it reads.
 */
export function clearPinOwnership(): void {
  $pinnedSessionOwners.set({})
  $unpinnedSessionProfiles.set({})
  explicitPinOwners.clear()
}

/**
 * Ids whose owner the USER set (a pin action in that profile).
 *
 * The pull pass also learns an owner — from the row it adopted — and that
 * one may move as the window rescopes (the tie between two profiles sharing
 * an id breaks towards the active gateway). A user-set owner is not up for
 * renegotiation: the pin belongs to the profile the user pinned it in, and
 * that is what keeps it invisible everywhere else.
 */
const explicitPinOwners = new Set<string>()

/** Record the owner the user chose for a pin. */
export function setExplicitPinOwner(sessionId: string, profile: null | string | undefined): void {
  setPinOwner(sessionId, profile)
  explicitPinOwners.add(sessionId)
}

/** Whether the owner of this pin was set by the user (not learned by the pull). */
export function isExplicitPinOwner(sessionId: string): boolean {
  return explicitPinOwners.has(sessionId)
}

/** Forget a pin's owner (the conversation is gone, or it was never owned). */
export function clearPinOwner(sessionId: string): void {
  explicitPinOwners.delete(sessionId)

  const owners = $pinnedSessionOwners.get()

  if (!(sessionId in owners)) {
    return
  }

  const next = { ...owners }

  delete next[sessionId]
  $pinnedSessionOwners.set(next)
}

/** The profiles in which this id was explicitly unpinned. */
export function unpinnedProfiles(sessionId: string): string[] {
  return $unpinnedSessionProfiles.get()[sessionId] ?? []
}

/** Record that the user unpinned this id in this profile. */
export function markSessionUnpinned(sessionId: string, profile: null | string | undefined): void {
  const key = (profile ?? '').trim()
  const records = $unpinnedSessionProfiles.get()
  const existing = records[sessionId] ?? []

  if (existing.includes(key)) {
    return
  }

  $unpinnedSessionProfiles.set({ ...records, [sessionId]: [...existing, key] })
}

/** Clear the tombstone for a profile (the server confirmed it, or the user re-pinned). */
export function clearSessionUnpinned(sessionId: string, profile: null | string | undefined): void {
  const key = (profile ?? '').trim()
  const records = $unpinnedSessionProfiles.get()
  const existing = records[sessionId]

  if (!existing || !existing.includes(key)) {
    return
  }

  const next = existing.filter(entry => entry !== key)

  if (next.length === 0) {
    const without = { ...records }

    delete without[sessionId]
    $unpinnedSessionProfiles.set(without)

    return
  }

  $unpinnedSessionProfiles.set({ ...records, [sessionId]: next })
}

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
export type SidebarOrdering = 'cost' | 'created' | 'manual' | 'status' | 'tokens' | 'updated'
/** The sort keys the menu offers; `manual` is entered by dragging, not picked. */
export type SidebarSortKey = Exclude<SidebarOrdering, 'manual'>
/** Optional per-row metadata the user can switch on. `preview` is card-only:
 *  the one-line row has nowhere to put a second line. */
export type SidebarRowMeta = 'cost' | 'pr' | 'preview' | 'profile' | 'tokens' | 'updated'

function oneOf<T extends string>(values: readonly T[], fallback: T): Codec<T> {
  return {
    decode: raw => (values.includes(raw as T) ? (raw as T) : fallback),
    encode: value => value
  }
}

function listOf<T extends string>(values: readonly T[]): Codec<T[]> {
  return {
    decode: raw => Codecs.stringArray.decode(raw).filter((item): item is T => values.includes(item as T)),
    encode: value => Codecs.stringArray.encode(value)
  }
}

const ROW_META: readonly SidebarRowMeta[] = ['cost', 'pr', 'preview', 'profile', 'tokens', 'updated']
const STATUS_FILTERS: readonly SessionStatusBucket[] = ['needs-input', 'working', 'unread', 'draft', 'idle']
const PR_FILTERS: readonly PullRequestBucket[] = ['open', 'draft', 'merged', 'closed', 'none']
export const SIDEBAR_SORT_KEYS: readonly SidebarSortKey[] = ['updated', 'created', 'status', 'tokens', 'cost']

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
  listOf(ROW_META)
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

export const $sidebarFiltersActive: ReadableAtom<boolean> = computed(
  [$sidebarStatusFilter, $sidebarProjectFilter, $sidebarProfileFilter, $sidebarPrFilter, $sidebarShowArchived],
  (statuses, projects, profiles, prs, archived) =>
    statuses.length > 0 || projects.length > 0 || profiles.length > 0 || prs.length > 0 || archived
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
export const $sessionsLimit = atom(SIDEBAR_SESSIONS_PAGE_SIZE)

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

  if (open) {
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
  setSidebarOpen(true)

  if (typeof window !== 'undefined') {
    window.setTimeout(() => window.dispatchEvent(new CustomEvent(SESSION_SEARCH_FOCUS_EVENT)), 0)
  }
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

function clearSidebarFilters() {
  $sidebarStatusFilter.set([])
  $sidebarProjectFilter.set([])
  $sidebarProfileFilter.set([])
  $sidebarPrFilter.set([])
  $sidebarShowArchived.set(false)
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

/**
 * Pin a session for the profile that OWNS it.
 *
 * `profile` is the owning profile of the conversation (the row's own
 * `profile`), not the profile the window happens to show. The pin's durable
 * record is `sessions.pinned` in that profile's state.db, so the owner is
 * what both scopes the pin (it is invisible in any other profile's sidebar)
 * and routes the write to the db that actually holds the flag.
 */
export function pinSession(sessionId: string, index?: number, profile?: null | string) {
  const prev = $pinnedSessionIds.get()

  setOrderIds($pinnedSessionIds, insertUniqueId(prev, sessionId, index ?? prev.filter(id => id !== sessionId).length))

  const owner = (profile ?? '').trim()

  if (owner) {
    setExplicitPinOwner(sessionId, owner)
    // Re-pinning clears the tombstone: the user wants this pin back.
    clearSessionUnpinned(sessionId, owner)
  }
}

/**
 * Unpin a session in the profile that owns it.
 *
 * The tombstone is what makes the unpin STICK: the local set drops the id and
 * the pull pass refuses to re-adopt it (the server row still says
 * `pinned: true` until the write lands), so the chat cannot come back pinned
 * after a refresh or a profile rescope. The tombstone is per profile — the
 * same id in another profile is a different conversation.
 */
export function unpinSession(sessionId: string, profile?: null | string) {
  setOrderIds(
    $pinnedSessionIds,
    $pinnedSessionIds.get().filter(id => id !== sessionId)
  )

  const owner = (profile ?? '').trim() || pinOwnerProfile(sessionId) || ''

  if (owner) {
    markSessionUnpinned(sessionId, owner)
  }
}

/**
 * Adopt a pin the SERVER reports, on a row this pull read.
 *
 * Unlike `pinSession` (the user's action), the owner here is LEARNED, not
 * chosen: it follows the row the pull adopted, so a tie between two
 * profiles sharing an id breaks the same way it always did (towards the
 * active gateway). It also never clears a tombstone — the pull refuses to
 * adopt a tombstoned pin at all.
 */
export function adoptPinnedSession(sessionId: string, profile: null | string | undefined): void {
  const prev = $pinnedSessionIds.get()

  if (!prev.includes(sessionId)) {
    setOrderIds($pinnedSessionIds, [...prev, sessionId])
  }

  setPinOwner(sessionId, profile)
}

/**
 * Drop a pin the SERVER reports as unpinned.
 *
 * The server is authoritative here, so this leaves no tombstone: the user
 * did not unpin it, the server did. The owner goes with it — there is no pin
 * left to own.
 */
export function forgetPinnedSession(sessionId: string): void {
  setOrderIds(
    $pinnedSessionIds,
    $pinnedSessionIds.get().filter(id => id !== sessionId)
  )
  clearPinOwner(sessionId)
}

/**
 * Whether a pinned id belongs to `profile` — i.e. whether it may show in that
 * profile's Pinned section.
 *
 * An id with no recorded owner is claimed by every profile: it predates the
 * owner map (or was set directly by a caller that knows no profile), and
 * hiding it would lose a pin the user can still see on the server.
 */
export function pinBelongsToProfile(sessionId: string, profile: null | string | undefined): boolean {
  const owner = pinOwnerProfile(sessionId)

  if (owner === null) {
    return true
  }

  return normalizeProfileKey(owner) === normalizeProfileKey(profile)
}

/** Whether the user explicitly unpinned this id in this profile. */
export function isUnpinnedInProfile(sessionId: string, profile: null | string | undefined): boolean {
  const key = normalizeProfileKey(profile)

  return unpinnedProfiles(sessionId).some(entry => normalizeProfileKey(entry) === key)
}

/**
 * The pinned ids that belong to `profile`.
 *
 * The stored list is the union of every profile's pins (one gateway, one
 * order), so a profile's own list is the subset whose OWNER is that profile.
 * An id with no recorded owner is left out here: it belongs to no profile
 * yet, and the row it resolves to decides (see `pinBelongsToProfile`).
 */
export function pinnedSessionIdsForProfile(profile: null | string | undefined): string[] {
  const key = normalizeProfileKey(profile)
  const owners = $pinnedSessionOwners.get()

  return $pinnedSessionIds.get().filter(id => {
    const owner = owners[id]

    return owner !== undefined && normalizeProfileKey(owner) === key
  })
}

// Apply a new pinned order from a drag. The dragged list only holds the pins
// that currently RESOLVE to a loaded row, so this is a permutation of a subset:
// re-slot the ids it names into the positions they already occupied, leaving
// any pin it doesn't mention (row not loaded yet) exactly where it was.
// Requiring both lists to be the same length instead let one unresolved pin
// silently discard the whole reorder.
export function setPinnedSessionOrder(ids: string[]) {
  const prev = $pinnedSessionIds.get()
  const pinned = new Set(prev)
  const moving = ids.filter(id => pinned.has(id))

  if (!moving.length) {
    return
  }

  const movingSet = new Set(moving)
  const next = [...prev]
  let cursor = 0

  prev.forEach((id, index) => {
    if (movingSet.has(id)) {
      next[index] = moving[cursor++]
    }
  })

  setOrderIds($pinnedSessionIds, next)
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
  if ($sessionsLimit.get() !== SIDEBAR_SESSIONS_PAGE_SIZE) {
    $sessionsLimit.set(SIDEBAR_SESSIONS_PAGE_SIZE)
  }
}
