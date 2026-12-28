import { atom, computed } from 'nanostores'

import { findGroup, findGroupOfPane } from '@/components/pane-shell/tree/model'
import {
  $activeTreeGroup,
  $collapsedTreeSides,
  $dismissedPanes,
  $hiddenTreePanes,
  $layoutTree,
  isPaneVisible,
  noteActiveTreeGroup,
  revealTreePane
} from '@/components/pane-shell/tree/store'
import { $workspaceMode } from '@/components/pane-shell/workspace-scope'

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

const rememberContentPane = () => {
  const groupId = $activeTreeGroup.get()
  const tree = $layoutTree.get()
  const active = groupId && tree ? findGroup(tree, groupId)?.active : undefined

  remember($lastContentPane, isChatPane, tree, groupId, active)
  // `$lastContentPane` keeps chats only; approval scope also remembers plugin workspaces.
  remember($lastApprovalContentPane, isApprovalContentPane, tree, groupId, active)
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

/** A group chat, or another plugin's workspace, is the content in front. `$focusedStoredSessionId`
 *  still names the chat viewed before it. */
export const $pluginWorkspaceInFront = computed([$lastApprovalContentPane, $layoutTree], (last, tree) => {
  const front = tree && last && findGroupOfPane(tree, last) ? last : tree && findGroupOfPane(tree, 'workspace')?.active

  return isApprovalContentPane(front ?? undefined) && !isChatPane(front ?? undefined)
})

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

  revealTreePane('workspace')
  noteActiveTreeGroup(null)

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
