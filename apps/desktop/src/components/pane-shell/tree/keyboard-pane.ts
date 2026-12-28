/**
 * The pane the keyboard was moved to with the directional keys (focus-neighbor.ts). While it holds the
 * keyboard, plain keys are its own: they step through it and never reach the chat's composer. A pane
 * the mouse was used in does not count: typing there still starts a message.
 */

import { OVERLAY_SURFACE } from '@/lib/keybinds/combo'

/** A full page (Settings, Agents, …) that covers the layout's zones in the redesign. */
export const PAGE_SURFACE = '[data-overlay-surface][data-page-surface]:not([data-in-tile])'

let held: HTMLElement | null = null

const contains = (pane: HTMLElement, el: Element) =>
  pane.contains(el) ||
  // A zone's kept-alive panes render in hosts outside it that repeat its id.
  Boolean(
    pane.dataset.treeGroup &&
      el.closest<HTMLElement>('[data-tree-group]')?.dataset.treeGroup === pane.dataset.treeGroup
  )

export function holdKeyboardPane(pane: HTMLElement | null): void {
  held = pane
}

/** Whether the user is moving by keyboard: a pane holds it, or lent it to a menu or dialog opened there. */
export const movingByKeyboard = (): boolean => Boolean(held?.isConnected)

/** The pane holding the keyboard, or null. Focus on the body still counts: a row that re-rendered away
 *  under the user drops focus there. */
export function keyboardPane(): HTMLElement | null {
  const active = document.activeElement

  return held?.isConnected && !held.closest('[inert]') && (!active || active === document.body || contains(held, active))
    ? held
    : null
}

/** Let go of the pane once the user clicks, or focus settles in another surface. A menu or dialog opened
 *  from the pane gives focus back to it, so passing through one keeps it. */
export function trackKeyboardPane(): () => void {
  const release = () => holdKeyboardPane(null)

  const onFocusIn = (event: FocusEvent) => {
    const target = event.target

    if (!held || !(target instanceof HTMLElement) || contains(held, target)) {
      return
    }

    // A page opened from the pane (Enter on Settings in the nav) focuses itself: the keyboard moves on to it.
    if (target.matches(PAGE_SURFACE)) {
      holdKeyboardPane(target)
    } else if (!target.closest(OVERLAY_SURFACE)) {
      release()
    }
  }

  window.addEventListener('pointerdown', release, true)
  window.addEventListener('focusin', onFocusIn, true)

  return () => {
    release()
    window.removeEventListener('pointerdown', release, true)
    window.removeEventListener('focusin', onFocusIn, true)
  }
}
