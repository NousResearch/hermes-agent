import { mainChatOccupied } from '@/app/open-session'
import { closeActiveTerminal } from '@/app/right-sidebar/terminal/terminals'
import { $workspaceIsPage } from '@/app/routes'
import { togglePaneReveal } from '@/components/pane-shell'
import { closeFocusedTreeTab } from '@/components/pane-shell/tree/close-focused-tab'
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

  return tile.ownerRoute ?? sessionOwnerRouteFromScope(tile.runtimeId ? runtimeSessionOwner(tile.runtimeId) : undefined)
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
export function closeWorkspaceTab(loadSessionIntoWorkspace?: LoadPromotedSession): boolean {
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

  if ($workspaceIsPage.get() || !mainChatOccupied($activeSessionId.get(), $selectedStoredSessionId.get())) {
    return false
  }

  requestFreshSession()

  return true
}

function focusedNarrowRightOverlay(): null | string {
  const active = document.activeElement
  const host = active instanceof Element ? active.closest<HTMLElement>('[data-narrow-overlay-side="right"]') : null

  return host?.dataset.narrowOverlay || null
}

/**
 * ⌘W — close the tab of the context you're in, by precedence:
 *   1. a focused remote bot screen → swallowed (belongs to the remote desktop),
 *   2. a focused local terminal → its active terminal tab,
 *   3. a focused narrow right-side overlay sheet → closes that overlay,
 *   4. the hovered / focused layout zone (chat strip, preview/page zone,
 *      right sidebar / Portal right side panel, or bottom tool panel) → its
 *      displayed tab (via `closeFocusedTreeTab`),
 *   5. the workspace tab itself — see `closeWorkspaceTab`.
 * Returns false when nothing closes, so ⌘W is a no-op — it never closes the
 * window. Shared by the keyboard path (Win/Linux) and the macOS
 * menu-accelerator IPC.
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

  const narrowRightOverlay = focusedNarrowRightOverlay()

  if (narrowRightOverlay) {
    togglePaneReveal(narrowRightOverlay, 'close')

    return true
  }

  // Close the displayed tab of the hovered/focused zone (including right side
  // panes like Overview / Files / Review, bottom tool panels, and secondary
  // chat/preview zones). The uncloseable workspace tab falls through to main.
  if (closeFocusedTreeTab()) {
    return true
  }

  return closeWorkspaceTab(loadSessionIntoWorkspace)
}
