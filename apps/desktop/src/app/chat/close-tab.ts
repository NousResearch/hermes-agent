import { mainChatOccupied } from '@/app/open-session'
import { closeActiveTerminal } from '@/app/right-sidebar/terminal/terminals'
import { $workspaceIsPage } from '@/app/routes'
import { $layoutTree, closeFocusedSessionTab, closeFocusedToolTab, setStripTabHidden } from '@/components/pane-shell/tree/store'
import { isFocusWithin } from '@/lib/keybinds/combo'
import { requestFreshSession } from '@/store/profile'
import { $activeSessionId, $selectedStoredSessionId } from '@/store/session'
import { type SessionOwnerRoute, sessionOwnerRouteFromScope } from '@/store/session-request-router'
import {
  $sessionTiles,
  closeSessionTile,
  nextSessionTileForWorkspace,
  runtimeSessionOwner
} from '@/store/session-states'

export type LoadPromotedSession = (storedSessionId: string, ownerRoute?: SessionOwnerRoute) => void

function promotedTileOwnerRoute(storedSessionId: string): SessionOwnerRoute | undefined {
  const tile = $sessionTiles.get().find(item => item.storedSessionId === storedSessionId)

  if (!tile) {
    return undefined
  }

  return (
    tile.ownerRoute ??
    sessionOwnerRouteFromScope(tile.runtimeId ? runtimeSessionOwner(tile.runtimeId) : undefined)
  )
}

/**
 * Close the MAIN tab. The workspace pane itself can't leave the tree, so
 * "closing" it means emptying it, and what fills the hole depends on what's
 * stacked beside it:
 *
 *  - session tabs stacked with it → the next one shifts INTO main (drop its
 *    tile, load it as the primary — the session stays alive, no busy prompt),
 *  - nothing stacked → main drops to a fresh "New session" draft.
 *
 * The second half is what makes the gesture honest when main is the ONLY tab:
 * ⌘W / ⌘-click / middle-click used to be a dead key there, since the only
 * available answer was "remove the pane", which this app never does.
 *
 * Returns false when there is nothing to close — a blank draft (already the
 * post-close state) or a full-page view (skills / artifacts, which isn't a
 * chat and owns no tab). ⌘W then stays a no-op; it never closes the window.
 *
 * `loadSessionIntoWorkspace` carries the app's route-based "load this session
 * into main"; omitting it disables the promotion half.
 */
type LayoutTreeNode =
  | { active?: string; panes: readonly string[]; type: 'group' }
  | { children: readonly LayoutTreeNode[]; type: 'split' }

/** Is the workspace tab the displayed tab of its group? A workspace tab that
 *  is not displayed holds no live chat — the chat lives on the active tile —
 *  so Close must judge the pane itself, not the global active session. */
function workspaceTabDisplayed(): boolean {
  const tree = $layoutTree.get() as LayoutTreeNode | null

  if (!tree) {
    return true
  }

  const scan = (node: LayoutTreeNode): boolean | null => {
    if (node.type === 'group') {
      return node.panes.includes('workspace') ? node.active === 'workspace' : null
    }

    for (const child of node.children) {
      const hit = scan(child)

      if (hit !== null) {
        return hit
      }
    }

    return null
  }

  return scan(tree) ?? false
}

export function closeWorkspaceTab(loadSessionIntoWorkspace?: LoadPromotedSession): boolean {
  const hasOtherChatTabs = $sessionTiles.get().length > 0
  const displayed = workspaceTabDisplayed()

  // A workspace tab that is not displayed has no chat to promote or reset.
  // Hiding it (a persisted hide-only record, cleared by revealTreePane) is what
  // the zone actually supports: the pane itself can never leave the tree.
  if (!displayed) {
    if (!hasOtherChatTabs) {
      return false
    }

    return setStripTabHidden('workspace', true)
  }

  const blankMain =
    !$workspaceIsPage.get() && !mainChatOccupied($activeSessionId.get(), $selectedStoredSessionId.get())

  // A BLANK displayed main with other chat tabs open: Close removes the empty
  // pane instead of promoting a tile into it. Dismissal is remembered, so boot
  // does not re-adopt it; starting a new chat reveals it again
  // (revealWorkspaceOnFreshDraft). With no other chat tab the last-tab rule
  // applies and the pane stays.
  if (blankMain && hasOtherChatTabs) {
    return setStripTabHidden('workspace', true)
  }

  // Order matters — close the tile FIRST so the selection homes to the
  // workspace instead of re-fronting the tile.
  if (loadSessionIntoWorkspace) {
    const next = nextSessionTileForWorkspace()

    if (next) {
      const ownerRoute = promotedTileOwnerRoute(next)
      closeSessionTile(next)

      if (ownerRoute) {
        loadSessionIntoWorkspace(next, ownerRoute)
      } else {
        loadSessionIntoWorkspace(next)
      }

      return true
    }
  }

  if ($workspaceIsPage.get() || blankMain) {
    return false
  }

  requestFreshSession()

  return true
}

/**
 * ⌘W — close the tab of the context you're in, by precedence:
 *   1. a focused terminal → its active terminal tab,
 *   2. the FOCUSED chat zone → its active tab (a session tile stacked into it).
 *   3. a focused TOOL PANEL zone (terminal / logs) → its active tab.
 *   4. the workspace tab itself — see `closeWorkspaceTab`.
 * Returns false when nothing closes, so ⌘W is a no-op — it never closes the
 * window. Shared by the keyboard path (Win/Linux) and the macOS
 * menu-accelerator IPC.
 *
 * Preview tabs need no rung of their own: they are layout-tree panes like any
 * other tab, so the focused-zone rungs close them through `closeTabPane`.
 *
 * Steps 2-4 follow the same focused zone ⌘1…⌘9 indexes, so a second chat zone
 * with its own tab strip closes ITS tab instead of main's.
 */
export function closeActiveTab(loadSessionIntoWorkspace?: LoadPromotedSession): boolean {
  // A remote bot screen borrows the terminal's keyboard ownership marker so bare keys reach it; ⌘W
  // there belongs to the remote desktop, never to a local terminal tab or the session tab behind it.
  if (isFocusWithin('[data-remote-screen]')) {
    return true
  }

  if (isFocusWithin('[data-terminal]')) {
    closeActiveTerminal()

    return true
  }

  // A closeable tab in the focused chat zone (a session tile that's the active
  // tab) closes outright; the uncloseable workspace tab falls through.
  if (closeFocusedSessionTab()) {
    return true
  }

  // A tool panel zone hosts no chat strip, so the chat rung skips it — but its
  // tabs close like any other. Without this ⌘W was dead over terminal / logs.
  if (closeFocusedToolTab()) {
    return true
  }

  return closeWorkspaceTab(loadSessionIntoWorkspace)
}
