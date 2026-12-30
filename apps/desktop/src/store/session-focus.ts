import { atom, computed } from 'nanostores'

import { findGroup, findGroupOfPane, type LayoutNode } from '@/components/pane-shell/tree/model'
import {
  $activeTreeGroup,
  $collapsedTreeSides,
  $dismissedPanes,
  $hiddenTreePanes,
  $layoutTree,
  $narrowViewport,
  displayedPaneInGroup,
  isPaneVisible,
  noteActiveTreeGroup,
  revealTreePane
} from '@/components/pane-shell/tree/store'
import { $routeCollapsedPanes } from '@/components/pane-shell/tree/store-route-collapse'
import { $workspaceMode, $workspaceOwnerKey } from '@/components/pane-shell/workspace-scope'

import { $selectedStoredSessionId, $sessions, lineageAliases } from './session'
import { $portalShell } from './shell-variant'
import { isRegisteredToolPanelPane } from './tool-panel-panes'
// A chat surface: the primary's workspace or a session tile. Everything else a
// zone can show — the sessions list, Files, Terminal, a preview tab — is chrome.
export const TILE_PANE_PREFIX = 'session-tile:'
const PLUGIN_PANE_PREFIX = 'plugin-workspace:'

const isChatPane = (paneId?: string): boolean => paneId === 'workspace' || Boolean(paneId?.startsWith(TILE_PANE_PREFIX))

// Chrome can own keyboard focus, but working in it (navigating the sessions
// list, browsing Files, typing in Terminal) must not replace the chat being
// worked in with the route's (possibly hidden) primary — the Files rail and
// statusbar follow this chat, so they would jump projects mid-click.
// Remember the pane: a preview can replace its group's active chat tab.
const $lastContentPane = atom<null | string>(null)
export const $lastApprovalContentPane = atom<null | string>(null)

// The chat tab the user was last actually in: the workspace chat or a session
// tile. A workspace page (Library, Hermes Market, …) fronts the workspace pane,
// which replaces the tree's active tab and leaves no trace of the tab the user
// left — the Chats destination reads this to return there instead of to the
// main chat.
export const $lastChatTabPane = atom<null | string>(null)

export const isApprovalContentPane = (paneId?: string): paneId is string =>
  isChatPane(paneId) || Boolean(paneId?.startsWith(PLUGIN_PANE_PREFIX) && !isRegisteredToolPanelPane(paneId))

// Chrome owns focus: follow the remembered group when it fronts another
// content pane (⌘1..9, drag-to-split) so a preview covering it later keeps it.
const remember = (
  store: typeof $lastContentPane,
  isContent: (paneId?: string) => boolean,
  tree: ReturnType<typeof $layoutTree.get>,
  groupId: null | string | undefined,
  active?: string
) => {
  if (!groupId || isContent(active)) {
    store.set(active ?? null)

    return
  }

  const last = store.get()
  const content = last && tree ? findGroupOfPane(tree, last) : null

  if (content && isContent(content.active)) {
    store.set(content.active)
  }
}

/** The session tile a group fronts as its active tab, if any. */
function tileActiveIn(tree: NonNullable<ReturnType<typeof $layoutTree.get>>): string | undefined {
  const active = findGroupOfPane(tree, 'workspace')?.active

  return active?.startsWith(TILE_PANE_PREFIX) ? active : undefined
}

const rememberContentPane = () => {
  const groupId = $activeTreeGroup.get()
  const tree = $layoutTree.get()
  const active = groupId && tree ? findGroup(tree, groupId)?.active : undefined

  remember($lastContentPane, isChatPane, tree, groupId, active)
  // `$lastContentPane` keeps chats only; approval scope also remembers plugin workspaces.
  remember($lastApprovalContentPane, isApprovalContentPane, tree, groupId, active)

  // A focused zone names the tab the user is in. With no zone focused (cold
  // start, or a page fronting the workspace pane) only a session tile in the
  // main group counts — the page's own 'workspace' front is the main chat, not a
  // tab the user picked.
  const chatTab = isChatPane(active) ? active : groupId || !tree ? undefined : tileActiveIn(tree)

  if (chatTab && chatTab !== $lastChatTabPane.get()) {
    $lastChatTabPane.set(chatTab)
  }
}

$activeTreeGroup.subscribe(rememberContentPane)
$layoutTree.listen(rememberContentPane)

/** The conversation in front, plugin workspaces (a group chat) included: the pane being worked in, or
 *  the one worked in last while chrome has focus, as long as it is on screen. */
export const $frontContentPane = computed(
  [$activeTreeGroup, $layoutTree, $lastApprovalContentPane, $dismissedPanes, $hiddenTreePanes, $collapsedTreeSides],
  (groupId, tree, remembered, dismissed, hidden): null | string => {
    const active = tree && groupId ? findGroup(tree, groupId)?.active : undefined
    const visible = (paneId?: null | string) => (paneId && isPaneVisible(paneId) ? paneId : undefined)

    // A preview fronting the remembered pane's group covers it without leaving it.
    const covered = (paneId: null | string) => {
      if (!paneId || !tree || hidden.has(paneId) || dismissed.has(paneId)) {
        return undefined
      }

      const front = findGroupOfPane(tree, paneId)?.active

      return front && !isApprovalContentPane(front) && visible(front) ? paneId : undefined
    }

    return (
      (isApprovalContentPane(active) && visible(active)) ||
      visible(remembered) ||
      covered(remembered) ||
      visible(tree ? findGroupOfPane(tree, 'workspace')?.active : undefined) ||
      null
    )
  }
)

/** The user moved into the main chat — a selection change, a sidebar pick of the
 *  session main already holds, a fresh draft. The workspace tab is the tab they are
 *  in now, so the Chats destination must not send them back to a tile they left.
 *  A page front (`revealWorkspacePane`) shows a page, not a chat the user picked,
 *  and must NOT call this or a remembered tile is lost. */
export function focusMainChatTab(): void {
  noteActiveTreeGroup(null)
  revealTreePane('workspace')

  // After the tree ops: fronting while a tile zone is still the focused zone
  // re-records that tile in rememberContentPane.
  if ($lastChatTabPane.get() !== 'workspace') {
    $lastChatTabPane.set('workspace')
  }
}

export const $focusedTreePaneId = computed(
  [$activeTreeGroup, $layoutTree, $workspaceMode, $lastContentPane],
  (groupId, tree, workspaceMode, lastContentPane) => {
    let active = groupId && tree ? findGroup(tree, groupId)?.active : undefined

    if (groupId && tree && !isChatPane(active)) {
      // Keep the remembered chat while chrome or a preview covers it.
      active =
        lastContentPane && findGroupOfPane(tree, lastContentPane)
          ? lastContentPane
          : findGroupOfPane(tree, 'workspace')?.active
    }

    if (active?.startsWith(TILE_PANE_PREFIX)) {
      return active
    }

    // Bot chats are tiles, never the primary selection. Sidebar roster focus
    // must not publish a null session and let the Bots home reclaim the chat.
    // With no zone noted (a reload, or a chat-list click then a tab switch), the
    // tab on screen in main's zone is the chat in front, not main's hidden one.
    if ((workspaceMode === 'bots' || !groupId) && tree) {
      const mainActive = findGroupOfPane(tree, 'workspace')?.active

      if (mainActive?.startsWith(TILE_PANE_PREFIX)) {
        return mainActive
      }
    }

    return active
  }
)

/** The stored id of the session the user is working in: a focused
 *  `session-tile:<storedId>` pane IS that session, anything else falls back to
 *  the route-driven primary selection.
 *
 *  Lives HERE, not in session-states.ts, because low-level stores (the preview
 *  rail) need it and session-states imports them — defining it there made
 *  `session-states` ⇄ `preview` a load cycle. The inputs (the layout tree and
 *  the primary selection) are both leaf stores, so every consumer can share one
 *  derivation without dragging session-states in. */
export const $focusedSessionIsTile = computed($focusedTreePaneId, active =>
  Boolean(active?.startsWith(TILE_PANE_PREFIX))
)

export const $focusedStoredSessionId = computed([$focusedTreePaneId, $selectedStoredSessionId], (active, selected) =>
  active?.startsWith(TILE_PANE_PREFIX) ? active.slice(TILE_PANE_PREFIX.length) : selected
)

/** Every chat surface on screen at once (HADESK-1349). The layout can show
 *  several zones side by side, so more than one session's chat is visible: each
 *  keeps its own preview tabs mounted. `primaryVisible` says the route's
 *  primary chat is on screen; `null` in `sessionIds` is that primary when its
 *  stored id is not known yet (a fresh draft's ownerless tabs). */
export interface VisibleChatSessions {
  primaryVisible: boolean
  sessionIds: ReadonlyArray<null | string>
}

interface VisibleChatScan {
  ids: (null | string)[]
  primary: boolean
}

const collectVisibleChats = (node: LayoutNode, selected: null | string, found: VisibleChatScan): void => {
  if (node.type === 'group') {
    // A minimized zone is a strip: its tabs show nothing.
    if (node.minimized) {
      return
    }

    // What the zone actually PAINTS: a hidden active tool (Files) stands aside
    // for the chat underneath instead of hiding that chat's preview.
    const active = displayedPaneInGroup(node)

    if (!active || !isChatPane(active)) {
      return
    }

    if (active.startsWith(TILE_PANE_PREFIX)) {
      found.ids.push(active.slice(TILE_PANE_PREFIX.length))
    } else {
      found.primary = true
      found.ids.push(selected)
    }

    return
  }

  for (const child of node.children) {
    collectVisibleChats(child, selected, found)
  }
}

/** Chats whose previews must stay mounted: the focused chat always counts (a
 *  preview stacked over it, and every caller before the layout exists — unit
 *  stores, boot — must keep its old drawer), then every chat the layout shows
 *  at once. A lone chat keeps exactly the previous drawer. */
export const $visibleChatSessions = computed(
  [
    $layoutTree,
    $hiddenTreePanes,
    $routeCollapsedPanes,
    $narrowViewport,
    $workspaceMode,
    $workspaceOwnerKey,
    $selectedStoredSessionId,
    $focusedStoredSessionId,
    $focusedTreePaneId
  ],
  (tree, _hidden, _hiddenByRoute, _narrow, _mode, _owner, selected, focused, focusedPane): VisibleChatSessions => {
    const found: VisibleChatScan = { ids: [], primary: false }

    if (tree) {
      collectVisibleChats(tree, selected, found)
    }

    return {
      primaryVisible:
        found.primary ||
        focusedPane === 'workspace' ||
        (found.ids.length === 0 && !focusedPane?.startsWith(TILE_PANE_PREFIX)),
      sessionIds: [...new Set([...found.ids, focused])]
    }
  }
)


/** The stored session of the chat tab the user was last in — the workspace chat
 *  or a session tile — or null when no chat tab has been focused, or the
 *  remembered tile is no longer open. */
export function lastChatTabSessionId(): null | string {
  const pane = $lastChatTabPane.get()

  if (!pane) {
    return null
  }

  if (!pane.startsWith(TILE_PANE_PREFIX)) {
    return $selectedStoredSessionId.get()
  }

  const tree = $layoutTree.get()

  return tree && !findGroupOfPane(tree, pane) ? null : pane.slice(TILE_PANE_PREFIX.length)
}

/** Front the workspace pane when `storedSessionId` names the chat MAIN already
 *  holds (through any compression-lineage alias). False when main holds
 *  another chat or nothing — the caller then owns the open.
 *
 *  The door for a Bot Mode roster click whose owner lost its tile: closing the
 *  main tab promotes a neighbouring tile INTO the workspace pane (dropping its
 *  tile, close-tab.ts), so the canonical Bot Chat lives in main with no tile
 *  left. The route already points at that session, so navigating is a no-op.
 *  Without this front, a zone parked on another bot's tile left the row click
 *  looking dead (#125899).
 *
 *  Lives HERE with `portalMainCopyIsOpen` because both answer "is this chat
 *  already on the one visible canvas?" — the question `session-states` asks
 *  when opening a tile, without pulling its own module into the answer. */
export function frontMainIfSelected(storedSessionId: string): boolean {
  const aliases = lineageAliases(storedSessionId, $sessions.get())

  if (!aliases.includes($selectedStoredSessionId.get() ?? '')) {
    return false
  }

  focusMainChatTab()

  return true
}

/** Portal shares ONE visible canvas between the workspace chat and its tiles: opening a Bot Chat
 *  that MAIN already shows would render the same transcript twice (two runtimes, two competing
 *  streams). An unscoped anchored drop transfers the exact selected chat (`session-drag` vacates
 *  main only after the destination tile exists), so that handoff stays exempt. Classic keeps a Bot
 *  tab independent, so it never dedupes. */
export function portalMainCopyIsOpen(
  aliases: readonly string[],
  existing: boolean,
  transfer?: { anchor?: string; rememberedBot: boolean; storedSessionId: string }
): boolean {
  const selected = $selectedStoredSessionId.get() ?? ''

  if (transfer?.rememberedBot && transfer.anchor && transfer.storedSessionId === selected) {
    return false
  }

  const tree = $layoutTree.get()

  return (
    !existing &&
    Boolean($portalShell.get()) &&
    aliases.includes(selected) &&
    Boolean(tree && findGroupOfPane(tree, 'workspace'))
  )
}
