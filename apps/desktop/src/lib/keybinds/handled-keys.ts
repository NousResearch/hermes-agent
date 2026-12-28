// Keydowns the window keybind dispatcher ran as a Hermes action, keyed to the
// action that ran. It cancels every chord it matches in capture, including one
// whose passthrough handler then declines, so `defaultPrevented` alone doesn't
// say an action ran. xterm ignores `defaultPrevented`; the terminal asks here
// before sending a key to the PTY.
const handled = new WeakMap<Event, string>()

export function markKeybindHandled(event: Event, actionId = ''): void {
  handled.set(event, actionId)
}

export function keybindHandled(event: Event): boolean {
  return handled.has(event)
}

/** The action the dispatcher ran for this keydown, or undefined when none ran. */
export function keybindHandledAction(event: Event): string | undefined {
  return handled.get(event)
}
