import { $shownOverlayPane } from './narrow-overlay-state'

/**
 * Cross-surface event: toggle-reveal a collapsed pane. Dispatched by the
 * keybinds (⌘B / ⌘G / titlebar toggles on narrow viewports) with the pane id
 * in `detail`; the layout tree's narrow overlays (tree/renderer.tsx) listen
 * and slide the pane over the grid.
 */
export const PANE_TOGGLE_REVEAL_EVENT = 'hermes:pane-toggle-reveal'

let overlaysHeld = false

/** Run an open the user did not ask for (an agent's): a narrow window's closed overlay stays closed, off the
 *  message box the user may be typing in. One already open moves to the pane, as for the user's own open. */
export function withoutPaneOverlays<T>(run: () => T): T {
  overlaysHeld = true

  try {
    return run()
  } finally {
    overlaysHeld = false
  }
}

/** Ask the narrow overlays to open, close or (with no mode) flip a collapsed pane. False when
 *  `withoutPaneOverlays` kept them closed. */
export function togglePaneReveal(id: string, mode?: 'close' | 'open' | 'toggle'): boolean {
  if (overlaysHeld && mode !== 'close' && !$shownOverlayPane.get()) {
    return false
  }

  window.dispatchEvent(new CustomEvent(PANE_TOGGLE_REVEAL_EVENT, { detail: { id, mode } }))

  return true
}
