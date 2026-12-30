import { isEditableTarget } from '@/lib/keybinds/combo'

let held = false

const release = (event: Event) => {
  const target = event.target instanceof Element ? event.target : null

  // Typing on, or clicking back into a text box, is still not a move to the terminal.
  if (target?.closest('[data-terminal]') || !isEditableTarget(target)) {
    held = false
    window.removeEventListener('pointerdown', release, true)
    window.removeEventListener('focusin', release, true)
  }
}

/** An agent is opening the terminal while the user may be typing: a shell takes the keyboard when it
 *  mounts and again when it is ready, seconds later. Held until the user turns to something else. */
export function holdTerminalFocus(): void {
  if (!held && isEditableTarget(document.activeElement)) {
    held = true
    window.addEventListener('pointerdown', release, true)
    window.addEventListener('focusin', release, true)
  }
}

export const terminalFocusHeld = (): boolean => held
