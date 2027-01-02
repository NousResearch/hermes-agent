/**
 * Ctrl/Cmd+F typed in a Browser page: the page answers first, as in browsers.
 * Only a press the page did not `preventDefault` opens the app's find bar. The
 * other browser keys (preview-guest-keys.ts) are heard the same way.
 *
 * Runs in the guest preload's isolated world, so the page can neither see nor
 * call it, and a scripted key press (`isTrusted` false) does nothing.
 *
 * Each frame with a preload answers for itself, whatever its site. Electron runs
 * none in a blank frame the page fills itself (editors do that) or in a frame
 * whose scripts are off, so every frame also listens in the same-origin ones
 * inside it. `findIsUnanswered` tells main which frames are left: there it
 * claims the key.
 */

// Relative, not `@hermes/shared`: esbuild bundles electron/ without tsconfig paths.
import { isLetterKey } from '../../shared/src/letter-key'

import { isPageChord, type PageKey } from './preview-guest-keys'

export const GUEST_FIND_CHANNEL = 'hermes:page-find'
/** A frame's preload is listening. */
export const GUEST_FIND_READY_CHANNEL = 'hermes:page-find-ready'

/** Frames of one site share the preload's world, so they see one event object: the first to hear it answers. */
const HEARD = Symbol.for('hermes:page-find')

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

interface GuestKeys {
  openFindBar: () => void
  /** Any other chord that the page left alone. */
  sendKey: (key: PageKey) => void
}

export function installGuestFind(top: Window, isMac: boolean, { openFindBar, sendKey }: GuestKeys): void {
  const onKeyDown = (event: KeyboardEvent & { [HEARD]?: true }) => {
    if (event[HEARD]) {
      return
    }

    event[HEARD] = true
    const { altKey: alt, code, ctrlKey: control, isComposing, key, metaKey: meta, shiftKey: shift } = event

    const pageKey = { altKey: alt, code, ctrlKey: control, key, metaKey: meta, shiftKey: shift }
    const isFind = isFindChord({ alt, code, control, isComposing, key, meta, shift }, isMac)
    const isChord = !isComposing && isPageChord(pageKey, isMac, event.getModifierState('AltGraph'))

    if (!event.isTrusted || event.repeat || !(isFind || isChord)) {
      return
    }

    // A task later every listener has run, whatever stopped the propagation.
    setTimeout(() => {
      if (event.defaultPrevented) {
        return
      }

      if (isFind) {
        openFindBar()
      } else {
        sendKey(pageKey)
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
  frameToken: string
  origin: string
  parent: Frame | null
}

/** Opaque origins: two frames that both report one still cannot reach each other. */
const OPAQUE_ORIGINS = new Set(['file://', 'null'])

/** Whether keys go to a frame without a preload that no frame around it can listen in either. */
export function findIsUnanswered(focused: Frame | null, isListening: (frame: Frame) => boolean): boolean {
  for (let frame = focused; frame?.parent; frame = frame.parent) {
    if (isListening(frame)) {
      return false
    }

    if (frame.origin !== frame.parent.origin || OPAQUE_ORIGINS.has(frame.origin)) {
      return true
    }
  }

  return false
}
