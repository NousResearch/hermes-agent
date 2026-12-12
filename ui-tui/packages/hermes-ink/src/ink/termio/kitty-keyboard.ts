/**
 * Kitty keyboard protocol stack ledger.
 *
 * Kitty-protocol terminals keep a separate keyboard-mode stack for the main
 * and the alternate screen, and a pop that empties a stack resets every flag
 * (https://sw.kovidgoyal.net/kitty/keyboard-protocol/#progressive-enhancement).
 * A blind `CSI < u` therefore pops whatever mode the shell or the user had set
 * before Hermes started. Every push and pop goes through here, so Hermes pops
 * only entries it pushed, on the screen it pushed them.
 */

import { DISABLE_KITTY_KEYBOARD, ENABLE_KITTY_KEYBOARD } from './csi.js'

const depth = { alt: 0, main: 0 }
let onAlt = false

const screen = () => (onAlt ? 'alt' : 'main')

/** Push our flags (CSI > 1 u) on the current screen's stack. */
export function push(): string {
  depth[screen()]++

  return ENABLE_KITTY_KEYBOARD
}

/** Pop one entry we pushed on the current screen; '' when we hold none there. */
export function pop(): string {
  const s = screen()

  if (depth[s] === 0) {
    return ''
  }

  depth[s]--

  return DISABLE_KITTY_KEYBOARD
}

/** Pop every entry we still hold on the current screen. */
export function popAll(): string {
  let out = ''

  for (let n = depth[screen()]; n > 0; n--) {
    out += pop()
  }

  return out
}

/** Call when writing ?1049h. Entering from main starts the alternate screen's stack empty. */
export function enterAlt(): void {
  if (!onAlt) {
    depth.alt = 0
  }

  onAlt = true
}

/** Sequence to write just before ?1049l: pops what we pushed on the alternate screen, then tracks main. */
export function leaveAlt(): string {
  const out = onAlt ? popAll() : ''

  onAlt = false

  return out
}

/** Pop-before-push re-assert: keeps depth at one without ever popping an entry we do not hold. */
export function reassert(skipKittyProtocol: boolean): string {
  return pop() + (skipKittyProtocol ? '' : push())
}

/** Before an external editor handoff: pop on our screen, then track the ?1049h the caller writes
 *  when it is not already on the alternate screen. */
export function handoff(altScreenActive: boolean): string {
  const out = pop()

  if (!altScreenActive) {
    enterAlt()
  }

  return out
}

/** After the handoff: fullscreen re-enters alt (''), otherwise the pops plus ?1049l back to main. */
export function resume(altScreenActive: boolean): string {
  if (altScreenActive) {
    enterAlt()

    return ''
  }

  return leaveAlt() + '\x1b[?1049l'
}
