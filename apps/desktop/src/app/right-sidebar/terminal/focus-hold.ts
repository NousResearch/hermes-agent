import { isEditableTarget } from '@/lib/keybinds/combo'

let held = false

/** The user opened or picked a terminal, or left the text box: the shell may take the keyboard again. */
export function releaseTerminalFocus(): void {
  held = false
  window.removeEventListener('pointerdown', onMove, true)
  window.removeEventListener('focusin', onMove, true)
}

function onMove(event: Event) {
  const target = event.target instanceof Element ? event.target : null

  // Typing on, or clicking back into a text box, is still not a move to the terminal.
  if (target?.closest('[data-terminal]') || !isEditableTarget(target)) {
    releaseTerminalFocus()
  }
}

/** An agent is opening the terminal while the user may be typing: a shell takes the keyboard when it
 *  mounts and again when it is ready, seconds later. Held until the user turns to something else. */
export function holdTerminalFocus(): void {
  if (isEditableTarget(document.activeElement)) {
    held = true
    window.addEventListener('pointerdown', onMove, true)
    window.addEventListener('focusin', onMove, true)
  }
}

export const terminalFocusHeld = (): boolean => held
