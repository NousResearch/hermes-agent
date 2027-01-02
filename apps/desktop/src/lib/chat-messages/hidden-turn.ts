import type { ChatMessage } from './types'

/**
 * Whether a stored row that draws nothing starts a turn of its own. A hidden prompt (a muted
 * notice's wake, a heartbeat, a goal control, a widget intent) is its own admitted turn, so the
 * reply after it is marked `afterHiddenPrompt` and the answer before it never folds into its work.
 * A `[System:` recovery nudge, and a hidden prompt that continues a stopped reply, go on with the
 * turn they are in: they neither start a turn nor cancel one already `pending` before any output.
 */
export function startsHiddenTurn(shown: null | string, content: unknown, stopped: unknown, pending = false): boolean {
  return pending || (shown === null && !stopped && !/^\s*\[System:/.test(String(content ?? '')))
}

/**
 * The live twin: a turn the backend starts with no row after the reply before it (a background
 * job's completion wakes the agent, a goal continues) is its own turn as well, so its first bubble
 * is marked `afterHiddenPrompt` like the stored reply. Unmarked, the fold read its calls as late
 * work of that earlier reply and hid them in the reply's old "Worked for" line the moment the turn
 * stopped being the live tail (a message sent to interrupt it). `turnAnchorId` is the newest row
 * when the turn started; a stopped reply the turn goes on with (`continued`) is the same turn.
 */
export function opensHiddenTurn(messages: readonly ChatMessage[], turnAnchorId: null | string | undefined): boolean {
  const anchor = messages.at(-1)

  return Boolean(turnAnchorId) && anchor?.id === turnAnchorId && anchor?.role === 'assistant' && !anchor?.continued
}

/** The mark a live turn's first bubble carries when that turn has no row of its own (`opensHiddenTurn`). */
export function hiddenTurnMark(
  state: { turnAnchorId?: null | string; turnLive?: boolean },
  messages: readonly ChatMessage[]
): { afterHiddenPrompt?: true } {
  return state.turnLive && opensHiddenTurn(messages, state.turnAnchorId) ? { afterHiddenPrompt: true } : {}
}
