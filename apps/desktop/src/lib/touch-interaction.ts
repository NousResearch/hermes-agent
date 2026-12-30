import { atom } from 'nanostores'

import { matchesQuery } from '@/hooks/use-media-query'
import { isBrowserHostedDesktop } from '@/lib/platform'

export const TOUCH_POINTER_QUERY = '(hover: none), (pointer: coarse)'

// One listener shared by every transcript bubble instead of a media-query hook
// per bubble. Guarded like `$narrowViewport`: jsdom and node test envs have no
// `matchMedia`.
const touchPointerQuery = typeof window !== 'undefined' ? window.matchMedia?.(TOUCH_POINTER_QUERY) : undefined

/** The browser-hosted Desktop's touch layout: a coarse-pointer / no-hover surface, the same query
 * the touch CSS keys on. Native Desktop keeps its hover layout on any pointer. */
export const $touchPointer = atom(isBrowserHostedDesktop() && Boolean(touchPointerQuery?.matches))

touchPointerQuery?.addEventListener('change', event => $touchPointer.set(isBrowserHostedDesktop() && event.matches))

const BROWSER_OWNED_TOUCH_TARGET =
  '[data-slot="aui_user-message-root"], [data-slot="aui_assistant-message-content"], [data-slot="aui_system-message-root"], [data-selectable-text="true"], input, textarea, [contenteditable]:not([contenteditable="false"]), a[href], img, video, audio'

/** A browser-host touch on text, editables, links or media: its long-press
 * belongs to the browser/OS (selection, paste, link and media callouts),
 * including the interval before selection handles exist. */
export function isBrowserOwnedTouch(event: Event): boolean {
  const element = event.target instanceof Element ? event.target : null

  return Boolean(isBrowserHostedDesktop() && element?.closest(BROWSER_OWNED_TOUCH_TARGET) && isTouchInteraction(event))
}

/** A touch or pen press inside an element that owns its context gestures (`data-context-menu-skip`: the
 * reaction bubble, a remote screen, whose hold is a right-click on the remote desktop): the hold is that
 * element's, so a pane's fallback menu must not open on it. Any host, native Desktop's touchscreen too. */
export function isContextGestureOwnerHold(event: Event): boolean {
  const element = event.target instanceof Element ? event.target : null
  const pointerType = (event as Event & { pointerType?: string }).pointerType

  return (pointerType === 'touch' || pointerType === 'pen') && Boolean(element?.closest('[data-context-menu-skip]'))
}

/** Context-menu/double-click events are not PointerEvents in every browser.
 * Prefer actual input evidence, then WebKit's coarse-pointer capability.
 * Touch handling is the browser-hosted Desktop's: native Desktop treats every
 * pointer, a touchscreen's included, as it always has. */
export function isTouchInteraction(event?: Event): boolean {
  if (!isBrowserHostedDesktop()) {
    return false
  }

  const input = event as
    (Event & { pointerType?: string; sourceCapabilities?: { firesTouchEvents?: boolean } }) | undefined

  if (input?.pointerType) {
    return input.pointerType === 'touch' || input.pointerType === 'pen'
  }

  if (input?.sourceCapabilities) {
    return input.sourceCapabilities.firesTouchEvents === true
  }

  return matchesQuery(TOUCH_POINTER_QUERY)
}
