import { mainChatOccupied } from '@/app/open-session'
import { closeActiveTerminal } from '@/app/right-sidebar/terminal/terminals'
import { $workspaceIsPage } from '@/app/routes'
import { togglePaneReveal } from '@/components/pane-shell'
import { $narrowOverlayPaneIds } from '@/components/pane-shell/narrow-overlay-state'
import { closeFocusedTreeTab } from '@/components/pane-shell/tree/close-focused-tab'
import { isDockedGuestFocused } from '@/components/pane-shell/tree/focused-guest'
import { registerPaneCloser } from '@/components/pane-shell/tree/pane-handlers'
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

/**
 * Own the MAIN tab's Close verb and keep it registered iff a real chat
 * occupies main. The tab strip derives the close affordance (✕ and the
 * middle-click / ⌘-click gesture) from a registered closer, so a blank draft
 * — which `closeWorkspaceTab` can only refuse — must carry NO closer: an
 * untitled placeholder tab with a ✕ that clears nothing is a dead control.
 * Occupancy is live: the closer lands as soon as a session is selected or
 * loaded, and unregisters again when main empties back to a draft.
 *
 * Returns the unbind (clears the closer and both listeners).
 */
export function bindWorkspaceCloser(loadSessionIntoWorkspace?: LoadPromotedSession): () => void {
  const sync = () => {
    if (mainChatOccupied($activeSessionId.get(), $selectedStoredSessionId.get())) {
      registerPaneCloser('workspace', () => void closeWorkspaceTab(loadSessionIntoWorkspace))
    } else {
      registerPaneCloser('workspace')
    }
  }

  sync()

  const stops = [$activeSessionId.listen(sync), $selectedStoredSessionId.listen(sync)]

  return () => {
    stops.forEach(stop => stop())
    registerPaneCloser('workspace')
  }
}

/**
 * ⌘W — close the tab or pane of the context you're in, by precedence:
 *   1. a focused remote bot screen → swallowed (belongs to the remote desktop),
 *   2. a focused local terminal → its active terminal tab,
 *   3. an open narrow overlay sheet (any side, tracked by `$narrowOverlayPaneIds`)
 *      → closes that overlay without reaching behind it to the chat — unless a
 *      `<webview>` docked in the layout (outside the sheet) holds focus: the
 *      ⌘W was typed in that page, so its tab closes instead,
 *   4. the hovered / focused layout zone (any closeable pane: chat strip,
 *      preview/page zone, side panel, bottom tool panel, or plugin pane) → its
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

  // A narrow overlay sheet floats modally above the layout tree. Read the
  // authoritative overlay store rather than DOM focus so clicking an overlay tab
  // (which prevents focus), clicking plain text, or focusing a keep-alive body
  // (like Browser) all close the sheet instead of the chat behind it.
  // The one exception is keyboard focus inside a DOCKED page: an edge hover
  // reveals the sheet without moving focus, so pointer position must not
  // steal a ⌘W typed in that page (#163609). A guest in the sheet still
  // closes the sheet.
  const [narrowOverlay] = $narrowOverlayPaneIds.get()

  if (narrowOverlay && !isDockedGuestFocused()) {
    togglePaneReveal(narrowOverlay, 'close')

    return true
  }

  // Close the displayed tab of the hovered/focused zone (chat strips, side
  // panels, bottom tool panels, preview/page zones, or plugin panes). The
  // uncloseable workspace tab falls through to main.
  if (closeFocusedTreeTab()) {
    return true
  }

  return closeWorkspaceTab(loadSessionIntoWorkspace)
}
