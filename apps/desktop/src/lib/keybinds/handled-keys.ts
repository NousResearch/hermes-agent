import { keybindActionClaimsTerminalChords } from './actions'

// Keydowns the window keybind dispatcher ran as a Hermes action, with the
// action that ran. It cancels every chord it matches in capture, including
// one whose passthrough handler then declines, so `defaultPrevented` alone
// doesn't say an action ran. xterm ignores `defaultPrevented`; the terminal
// asks here before sending a key to the PTY.
const handled = new WeakMap<Event, string>()

export function markKeybindHandled(event: Event, actionId: string): void {
  handled.set(event, actionId)
}

export function keybindHandled(event: Event): boolean {
  return handled.has(event)
}

/** The dispatcher ran an action that claims its chord from the terminal
 *  (`terminalFocusPolicy`), so the shell must not also receive the key. */
export function keybindClaimedFromTerminal(event: Event): boolean {
  const actionId = handled.get(event)

  return actionId !== undefined && keybindActionClaimsTerminalChords(actionId)
}
