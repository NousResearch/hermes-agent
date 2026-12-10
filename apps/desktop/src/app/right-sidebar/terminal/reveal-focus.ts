import { paletteToggle } from '@/app/command-palette/contrib'
import { hideDeveloperToolPanel, prepareDeveloperToolPanel } from '@/app/redesign/developer-tool-panel'
import { isPaneVisible, restoreTreePane, togglePaneVisible } from '@/components/pane-shell/tree/store'
import { Terminal } from '@/lib/icons'
import { isFocusWithin } from '@/lib/keybinds/combo'
import { trackArea } from '@/store/desktop-metrics'

// Only the interactive PTY instance: the read-only agent mirror and the bot
// remote screen also carry the shared [data-terminal] keyboard-ownership
// marker (type-to-focus stands down for them), but they are not this pane's
// keyboard surface. Scoping to the PTY keeps the surface-click reach and the
// drift guard from reclaiming the keyboard out from under those surfaces.
const TERMINAL_FOCUS_SCOPE = '[data-interactive-terminal]'

// Inactive tabs carry `invisible`. The on-screen instance does not, so this
// never targets a keep-alive tab that is not the keyboard surface. xterm's
// helper textarea is its real keyboard input — the same element the clipboard
// helper writes a selection into.
const FOCUS_TARGET = `${TERMINAL_FOCUS_SCOPE}:not(.invisible) .xterm-helper-textarea`

// The pane layout settles over a couple of frames (slot rect chase, theme
// repaint), and the composer focus bus can steal the keyboard on the macrotask
// between them. Three frames covers that settle plus one re-assert, then stops
// so a later deliberate click in the composer is not a focus fight.
const REVEAL_FOCUS_ATTEMPTS = 3

/**
 * Take keyboard focus for the on-screen terminal. Every user reveal (Ctrl+`,
 * the palette row, the statusbar pill) and every tab activation claims the
 * keyboard itself and takes it back if the composer wins the next frame:
 * terminals stay mounted while the pane is hidden or inactive, so the
 * activation effect that calls `term.focus()` does not re-run for them.
 */
export function focusActiveTerminal(): void {
  scheduleFocusAttempt(REVEAL_FOCUS_ATTEMPTS)
}

// The pane-shell tab strip activates panes directly and never routes through
// toggleTerminalPane, so a tap on the Terminal tab is a reveal the toggle
// never hears about. One capture-phase listener sees the tap before the
// strip's own handler; the rAF attempts then land after activation and after
// the composer focus bus's macrotask steal. Guarded like every attempt: a
// tap that leaves the pane hidden (middle-click close) focuses nothing.
let stripFocusInstalled = false

// Controls inside the terminal pane (its rail tabs, hide/new buttons, context
// menus) own their click. Only a click on the pane's own surface — padding, the
// scrollbar, the empty area under the last line — is a reach for the keyboard.
const TERMINAL_CONTROL = 'a[href], button, input, select, [role="menu"], [role="menuitem"], [role="tab"]'

// A click is the user choosing a surface. The body-focus guard below must never
// argue with one: a click that lands outside the terminal parks the keyboard
// wherever the user put it until the terminal is reached for again (a click in
// the pane, or focus arriving inside it).
let pointerClaimedOutside = false

export function installTerminalStripFocus(): void {
  if (stripFocusInstalled || typeof document === 'undefined') {
    return
  }

  stripFocusInstalled = true

  document.addEventListener(
    'pointerdown',
    event => {
      const target = event.target

      if (!(target instanceof Element)) {
        return
      }

      const onTerminalTab = Boolean(target.closest('[data-tree-tab="terminal"]'))
      const onTerminalSurface = Boolean(target.closest(TERMINAL_FOCUS_SCOPE)) && !target.closest(TERMINAL_CONTROL)

      if (onTerminalTab || onTerminalSurface) {
        pointerClaimedOutside = false
        focusActiveTerminal()

        return
      }

      pointerClaimedOutside = true
    },
    { capture: true }
  )

  // Focus arriving in the terminal is the user (or a reveal) reaching for it.
  document.addEventListener(
    'focusin',
    event => {
      const target = event.target

      if (target instanceof Element && target.closest(TERMINAL_FOCUS_SCOPE)) {
        pointerClaimedOutside = false
      }
    },
    { capture: true }
  )

  // A terminal stays mounted while its pane moves, re-renders or swaps tabs, so
  // the keyboard can fall to the document body with no click behind it. Nothing
  // re-asserts it there — xterm's activation effect does not re-run for a kept
  // terminal — and the next keystroke becomes a chat draft through
  // type-to-focus. Claim it back, but only when focus is genuinely unowned: a
  // click elsewhere, or focus landing on another control, is the user's choice.
  document.addEventListener(
    'focusout',
    event => {
      const from = event.target

      if (!(from instanceof Element) || !from.closest(TERMINAL_FOCUS_SCOPE)) {
        return
      }

      if (!isPaneVisible('terminal') || pointerClaimedOutside) {
        return
      }

      window.setTimeout(() => {
        const active = document.activeElement

        if (active && active !== document.body && active !== document.documentElement) {
          return
        }

        scheduleFocusAttempt(1)
      }, 0)
    },
    { capture: true }
  )
}

function scheduleFocusAttempt(attempts: number): void {
  window.requestAnimationFrame(() => {
    // A hide that lands before the settle window ends must not pull the
    // keyboard back onto a pane the user just closed.
    if (!isPaneVisible('terminal') || isFocusWithin(TERMINAL_FOCUS_SCOPE)) {
      return
    }

    document.querySelector<HTMLTextAreaElement>(FOCUS_TARGET)?.focus()

    if (attempts > 1) {
      scheduleFocusAttempt(attempts - 1)
    }
  })
}

/**
 * User toggle of the terminal pane. The reveal direction claims keyboard
 * focus; the hide direction does not.
 */
export function toggleTerminalPane(): void {
  const revealed = !isPaneVisible('terminal')

  if (revealed) {
    prepareDeveloperToolPanel('terminal')
    restoreTreePane('terminal')
  } else if (!hideDeveloperToolPanel('terminal')) {
    togglePaneVisible('terminal')
  }

  trackArea('terminal_pane', revealed)

  if (revealed) {
    focusActiveTerminal()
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
  get: () => isPaneVisible('terminal'),
  set: () => toggleTerminalPane()
})
