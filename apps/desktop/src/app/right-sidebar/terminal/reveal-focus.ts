import { computed } from 'nanostores'

import { paletteToggle } from '@/app/command-palette/contrib'
import { hideDeveloperToolPanel, prepareDeveloperToolPanel } from '@/app/redesign/developer-tool-panel'
import { $expandedPane, restoreExpandedPane } from '@/components/pane-shell/tree/expanded-pane'
import { $paneVisible, isPaneVisible, restoreTreePane, togglePaneVisible } from '@/components/pane-shell/tree/store'
import { Terminal } from '@/lib/icons'
import { isFocusWithin } from '@/lib/keybinds/combo'
import { trackArea } from '@/store/desktop-metrics'

import { releaseTerminalFocus } from './focus-hold'

/** The terminal pane is shown and no expanded page lies over it. */
export const $terminalOnScreen = computed(
  [$paneVisible('terminal'), $expandedPane],
  (visible, grown) => visible && grown === null
)

export const TERMINAL_FOCUS_SCOPE = '[data-terminal]'

// Inactive tabs carry `invisible`. The on-screen instance does not, so this
// never targets a keep-alive tab that is not the keyboard surface. xterm's
// helper textarea is its real keyboard input — the same element the clipboard
// helper writes a selection into.
export const TERMINAL_INPUT = `${TERMINAL_FOCUS_SCOPE}:not(.invisible) .xterm-helper-textarea`

// The pane layout settles over a couple of frames (slot rect chase, theme
// repaint), and the composer focus bus can steal the keyboard on the macrotask
// between them. Three frames covers that settle plus one re-assert, then stops
// so a later deliberate click in the composer is not a focus fight.
const REVEAL_FOCUS_ATTEMPTS = 3

/**
 * Take keyboard focus for the active terminal once its pane has been revealed.
 *
 * Terminals stay mounted while the pane is hidden, so the activation effect
 * that calls `term.focus()` does not re-run on reveal. Every user reveal
 * (Ctrl+`, the palette row, the statusbar pill) has to claim the keyboard
 * itself and take it back if the composer wins the next frame.
 */
function focusRevealedTerminal(): void {
  scheduleFocusAttempt(REVEAL_FOCUS_ATTEMPTS)
}

function scheduleFocusAttempt(attempts: number): void {
  window.requestAnimationFrame(() => {
    // A hide that lands before the settle window ends must not pull the
    // keyboard back onto a pane the user just closed.
    if (!isPaneVisible('terminal') || isFocusWithin(TERMINAL_FOCUS_SCOPE)) {
      return
    }

    document.querySelector<HTMLTextAreaElement>(TERMINAL_INPUT)?.focus()

    if (attempts > 1) {
      scheduleFocusAttempt(attempts - 1)
    }
  })
}

/**
 * User toggle of the terminal pane. The reveal direction claims keyboard
 * focus; the hide direction does not. A terminal under an expanded page is not on
 * screen: asking for it gives the layout back and shows it.
 */
export function toggleTerminalPane(): void {
  const revealed = !$terminalOnScreen.get()

  if (revealed) {
    releaseTerminalFocus()
    restoreExpandedPane()

    if (!isPaneVisible('terminal')) {
      prepareDeveloperToolPanel('terminal')
      restoreTreePane('terminal')
    }
  } else if (!hideDeveloperToolPanel('terminal')) {
    togglePaneVisible('terminal')
  }

  trackArea('terminal_pane', revealed)

  if (revealed) {
    focusRevealedTerminal()
  }
}

/**
 * ⌘K door onto the same pane the keybind and statusbar pill flip — was a
 * one-way "open" row under Go to, so it never showed on/off and couldn't hide.
 * Reads the TREE like every other pane toggle: `$terminalTakeover` stays true
 * behind a stacked sibling tab or a minimized zone, which would light the row
 * "on" for a terminal that isn't on screen.
 *
 * Lives here, not inline in the contrib controller, so the reveal-focus test
 * drives the real row without importing the whole app graph.
 */
export const terminalPaletteToggle = paletteToggle({
  id: 'view.showTerminal',
  label: 'Toggle terminal',
  action: 'view.showTerminal',
  icon: Terminal,
  keywords: ['terminal', 'shell', 'console', 'pty'],
  get: () => $terminalOnScreen.get(),
  set: () => toggleTerminalPane()
})
