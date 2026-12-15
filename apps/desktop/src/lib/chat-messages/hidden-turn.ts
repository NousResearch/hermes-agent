/**
 * Whether a stored row that draws nothing starts a turn of its own. A hidden prompt (a muted
 * notice's wake, a heartbeat, a goal control, a widget intent) is its own admitted turn, so the
 * reply after it is marked `afterHiddenPrompt` and the answer before it never folds into its work.
 * A `[System:` recovery nudge, and a hidden prompt that continues a stopped reply, go on with the
 * turn they are in.
 */
export function startsHiddenTurn(shown: null | string, content: unknown, stopped: unknown): boolean {
  return shown === null && !stopped && !/^\s*\[System:/.test(String(content ?? ''))
}
