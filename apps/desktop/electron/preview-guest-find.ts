/**
 * Ctrl/Cmd+F typed in a Browser page: the page answers first, as in browsers.
 * Only a press the page did not `preventDefault` opens the app's find bar.
 *
 * Runs in the guest preload's isolated world, so the page can neither see nor
 * call it, and a scripted key press (`isTrusted` false) does nothing.
 *
 * The preload lives in the top frame only. Editors often type into a hidden
 * same-origin frame, so those frames are listened to from here. Nothing here
 * can reach a cross-origin frame: `focusIsOutOfReach` tells main, which claims
 * the key itself in that one case.
 */

import { isLetterKey } from './preview-guest-escape'

export const GUEST_FIND_CHANNEL = 'hermes:page-find'

interface FindChord {
  alt: boolean
  code?: string
  control: boolean
  isComposing?: boolean
  key: string
  meta: boolean
  shift: boolean
}

/** Exactly Cmd+F on macOS, Ctrl+F elsewhere: Ctrl+F on a Mac moves the caret. */
export function isFindChord(input: FindChord, isMac: boolean): boolean {
  const mod = isMac ? input.meta && !input.control : input.control && !input.meta

  return mod && !input.alt && !input.shift && isLetterKey(input, 'f')
}

export function installGuestFind(top: Window, isMac: boolean, openFindBar: () => void): void {
  const onKeyDown = (event: KeyboardEvent) => {
    const { altKey: alt, code, ctrlKey: control, isComposing, key, metaKey: meta, shiftKey: shift } = event

    if (!event.isTrusted || event.repeat || !isFindChord({ alt, code, control, isComposing, key, meta, shift }, isMac)) {
      return
    }

    // A task later every listener has run, whatever stopped the propagation.
    setTimeout(() => {
      if (!event.defaultPrevented) {
        openFindBar()
      }
    })
  }

  const listenIn = (frame: unknown) => {
    const inner = (frame as HTMLIFrameElement | null)?.contentDocument?.defaultView

    if (inner) {
      listen(inner)
    }
  }

  const onLoad = (event: Event) => listenIn(event.target)

  // Focus entering a frame blurs the window around it. `document.open()` drops
  // a frame's listeners without a load, so they are put back here too.
  const onBlur = (event: FocusEvent) => listenIn((event.target as Window).document?.activeElement)

  // Adding the same function twice is a no-op, so this can run at any time.
  const listen = (target: Window) => {
    target.addEventListener('keydown', onKeyDown, true)
    target.addEventListener('blur', onBlur)
    target.document.addEventListener('load', onLoad, true)
  }

  listen(top)
}

interface Frame {
  origin: string
  parent: Frame | null
}

/** Opaque origins: two frames that both report one still cannot reach each other. */
const OPAQUE_ORIGINS = new Set(['file://', 'null'])

/** Whether keys go to a frame the listeners above cannot be installed in. */
export function focusIsOutOfReach(focused: Frame | null, top: Frame): boolean {
  for (let frame = focused; frame?.parent; frame = frame.parent) {
    if (frame.origin !== top.origin || OPAQUE_ORIGINS.has(frame.origin)) {
      return true
    }
  }

  return false
}
