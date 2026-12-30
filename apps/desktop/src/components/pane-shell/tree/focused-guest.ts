/**
 * The keyboard-focused `<webview>` guest, as the host renderer sees it.
 *
 * While a guest holds focus the host can only see the `<webview>` element as
 * `document.activeElement`, and its keys reach the host solely through main's
 * guest `before-input-event` hook (electron/preview-guest-escape.ts) — so a ⌘W
 * arriving now was typed INSIDE that page (#163609). Pure DOM reads, no store
 * dependencies, so both ⌘W owners (close-tab.ts and close-focused-tab.ts) can
 * share one definition.
 */

/** A narrow overlay sheet's chrome and its kept-alive guest host. */
const OVERLAY_SELECTOR = '[data-narrow-overlay], [data-pane-overlay]'

function focusedGuest(): HTMLElement | null {
  const focused = typeof document === 'undefined' ? null : document.activeElement

  return focused instanceof HTMLElement && focused.tagName === 'WEBVIEW' ? focused : null
}

/** The layout-tree group id hosting the focused guest, if any. */
export function focusedGuestGroupId(): null | string {
  return focusedGuest()?.closest<HTMLElement>('[data-tree-group]')?.dataset.treeGroup ?? null
}

/**
 * A focused guest docked in the layout — i.e. NOT shown inside a narrow
 * overlay sheet. Its ⌘W must close its own tab even while a hover-revealed or
 * pinned sheet is open elsewhere; a guest inside the sheet still closes the
 * sheet.
 */
export function isDockedGuestFocused(): boolean {
  const guest = focusedGuest()

  return Boolean(guest?.closest('[data-tree-group]') && !guest.closest(OVERLAY_SELECTOR))
}
