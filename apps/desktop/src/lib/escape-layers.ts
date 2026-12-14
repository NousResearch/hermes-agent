/**
 * Ordered Escape ownership for the app's transient window-level layers.
 *
 * Several surfaces bind their own `window` `keydown` Escape handler (narrow-pane
 * reveal, layout edit mode, the zone editor, full-page overlays). Without a
 * shared order a single Escape fired all of them at once — closing a pinned
 * pane *and* exiting edit mode, or dismissing an overlay *and* the pane beneath
 * it. Radix dialogs already stop propagation / preventDefault, so this is only
 * about the app's own handlers.
 *
 * Contract for a layer handler:
 *   1. bail if `event.defaultPrevented` (a higher, propagation-stopping layer
 *      — a Radix dialog — already handled it);
 *   2. bail unless `isTopEscapeLayer(myPriority)` (a higher app layer is open);
 *   3. otherwise act and `event.preventDefault()`.
 *
 * A layer registers its priority (via `pushEscapeLayer`) only while it's open.
 */

// Higher number = closer to the user. Gaps leave room to slot new layers.
export const ESCAPE_PRIORITY = {
  // A redesign splash in the chat area (app/discovery/splash-surface.tsx): the lowest layer, so Esc
  // closes anything opened over it first.
  splash: 5,
  narrowOverlay: 10,
  layoutEdit: 20,
  zoneEditor: 30,
  overlay: 40,
  // A redesign sheet below wide (app/shell/shell-sheet.ts): it opens over a page, so Esc closes the
  // sheet before the page under it.
  sheet: 45,
  // A chat link's hover/focus info card (the GitHub pull-request card): a transient tooltip over the
  // transcript, so Esc dismisses it before the sheet or page under it and never also stops the turn.
  linkCard: 47,
  // A pending quote reply above the composer (HADESK-838): Esc cancels the quote first, never the
  // running turn underneath. Below linkCard so an open info card still dismisses first.
  replyBar: 46,
  // The sidebar's hover/focus subagent popover (HADESK-284): a transient tooltip over whatever page or
  // sheet is open, so Esc dismisses it first and never also stops the turn behind it.
  subagentPopover: 48,
  // An in-flight pane drag: Esc means "abort the drag", never ALSO exit edit
  // mode / close the overlay the drag started over. Registered only for the
  // drag's few-hundred-ms lifetime (drag-session.ts).
  drag: 50
} as const

const active = new Map<symbol, number>()

/** Register a layer as open; call the returned disposer when it closes. */
export function pushEscapeLayer(priority: number): () => void {
  const key = Symbol('escape-layer')
  active.set(key, priority)

  return () => {
    active.delete(key)
  }
}

/** True when no open layer outranks `priority`, so its handler should act. */
export function isTopEscapeLayer(priority: number): boolean {
  for (const p of active.values()) {
    if (p > priority) {
      return false
    }
  }

  return true
}
