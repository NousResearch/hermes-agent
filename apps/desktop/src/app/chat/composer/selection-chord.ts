import { isElementInHiddenPane } from '@/components/pane-shell/pane-visibility'
import { isComposerChord } from '@/lib/keybinds/chords'
import { isFocusWithin } from '@/lib/keybinds/combo'

/** What ⌘/Ctrl+L would send from a surface right now, or null when nothing is selected there. */
export type SelectionSender = () => (() => void) | null

const senders = new Map<HTMLElement, SelectionSender>()

function pendingSend(): (() => void) | null {
  // In a terminal the chord is the terminal's: its own selection, else clear-screen.
  if (isFocusWithin('[data-terminal]')) {
    return null
  }

  // Background tabs stay mounted with their selection; only what is on screen may answer.
  const visible = [...senders].filter(([root]) => !isElementInHiddenPane(root))
  const focused = visible.filter(([root]) => root.contains(document.activeElement))

  for (const [, sender] of [...focused, ...visible]) {
    const send = sender()

    if (send) {
      return send
    }
  }

  return null
}

/** The terminal listens on the same window phase and would send the page's selection too. */
export const fileSelectionOwnsChord = (): boolean => pendingSend() !== null

// Capture phase, so it runs before the bubble-phase focus chord (focus-chord.ts).
function onKeyDown(event: KeyboardEvent): void {
  if (event.defaultPrevented || !isComposerChord(event)) {
    return
  }

  const send = pendingSend()

  if (send) {
    event.preventDefault()
    event.stopPropagation()
    send()
  }
}

/** Let the file shown in `root` answer ⌘/Ctrl+L with its selection. Returns the unregister. */
export function registerSelectionSender(root: HTMLElement, sender: SelectionSender): () => void {
  if (senders.size === 0) {
    window.addEventListener('keydown', onKeyDown, { capture: true })
  }

  senders.set(root, sender)

  return () => {
    if (senders.get(root) === sender) {
      senders.delete(root)
    }

    if (senders.size === 0) {
      window.removeEventListener('keydown', onKeyDown, { capture: true })
    }
  }
}
