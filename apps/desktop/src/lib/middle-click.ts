import type * as React from 'react'

/** `MouseEvent.button` for the middle (wheel) button. */
const MIDDLE_BUTTON = 1

/** ⌘-click (metaKey + primary button) — the Mac has no middle button, so this
 *  is the trackpad equivalent of middle-click-to-close. Guarded on metaKey so
 *  it never collides with left-click (activate/drag) or ⌃-click (macOS context
 *  menu). */
export const isMetaClose = (event: { button: number; metaKey: boolean }) => event.button === 0 && event.metaKey

/** Where the current middle press started. One pointer holds one button, so a
 *  single slot is the whole state, and it's only ever compared by identity in
 *  the pointerup right after — a value left behind by a press released
 *  elsewhere is inert, not stale. */
let pressedOn: EventTarget | null = null
let resetListenerInstalled = false

function ensureMiddlePressReset(): void {
  if (resetListenerInstalled || typeof window === 'undefined') {
    return
  }

  resetListenerInstalled = true
  // A press that started on a row and released on a portaled tooltip skips the
  // row's pointerup. Clearing on every capture-phase middle press guarantees a
  // later press on empty space followed by a release on that row never fires it.
  window.addEventListener(
    'pointerdown',
    event => {
      if (event.button === MIDDLE_BUTTON) {
        pressedOn = null
      }
    },
    true
  )
}

/**
 * Middle-click as a gesture that survives a real three-button mouse.
 *
 * `auxclick` is the obvious event and the wrong one to build on. Windows and
 * Linux Chromium answer a middle press inside a scroller by starting the
 * AUTOSCROLL pan, and the mouseup that ends the pan is spent stopping it
 * instead of completing a click — so `auxclick` never arrives. Every surface
 * carrying this gesture (tab strips, the session list, the terminal rail) is a
 * scroller, which is why it only ever worked on macOS, where autoscroll
 * doesn't exist.
 *
 * Pointer events fire either way, so the gesture arms on pointerdown and is
 * spent on the pointerup over the SAME element — press one tab, release on
 * another and nothing happens (Chrome / VS Code semantics). mousedown's default
 * dies on every middle press, action or not, so the pan widget can't appear on
 * a surface that owns the button.
 *
 * The pointerup default dies too. Chromium on Linux pastes the PRIMARY
 * selection into whichever editable still has focus when the middle button is
 * released, even though the pointer is over the tab — and cancelling mousedown
 * is exactly what kept the composer focused. Without this, middle-clicking a
 * tab to close it also dumps the last-selected text into the draft. Surfaces
 * that do not own the middle button (the chat composer) keep the native paste.
 *
 * A plain factory, not a hook: tab strips call it inside `map()`.
 */
export function middleClickHandlers(action: (() => void) | undefined) {
  ensureMiddlePressReset()

  return {
    onMouseDown: (event: React.MouseEvent) => {
      if (event.button === MIDDLE_BUTTON) {
        event.preventDefault()
      }
    },

    onPointerDown: (event: React.PointerEvent) => {
      if (event.button === MIDDLE_BUTTON) {
        pressedOn = action ? event.currentTarget : null
      }
    },

    onPointerUp: (event: React.PointerEvent) => {
      if (event.button !== MIDDLE_BUTTON) {
        return
      }

      // Keep Chromium's Linux middle-click paste from firing into the focused
      // composer while a surface that owns the middle button consumes the
      // release. Non-middle buttons keep their default.
      event.preventDefault()

      const armed = pressedOn === event.currentTarget
      pressedOn = null

      if (armed) {
        action?.()
      }
    }
  }
}
