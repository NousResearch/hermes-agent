/**
 * Next-prompt suggestions: the one client rule every composer (Desktop, TUI, classic CLI port,
 * mobile) applies to the gateway's `prompt.suggestion` event.
 *
 * After a person's turn the gateway predicts the message they are likely to type next and publishes
 * `{text, turn_id}`, where `turn_id` is that turn's `message.start` identity. It publishes only while
 * the session is still idle on that turn, so on a live stream the suggestion always arrives after the
 * turn's `message.complete` and before the next `message.start`. A composer still checks the anchor
 * itself: a replayed or reordered stream (reconnect, another emitter) must never paint a suggestion
 * for an older turn.
 *
 * Feed every `message.start`, `message.complete` and `prompt.suggestion` frame of a session to
 * `trackPromptSuggestion` in wire order, then ask `offeredPromptSuggestion` what to paint. Accepting
 * (Tab, Right arrow at an empty draft, a tap) only fills the draft; nothing is ever sent for the user.
 */

export interface PromptSuggestionTrack {
  /** Esc hid this turn's suggestion; the next turn's suggestion shows again. */
  dismissed: boolean
  /** The newest `message.start` turn id seen, or null before any (or when it carried none). */
  turnId: null | string
  /** That turn's `message.complete` arrived. */
  turnDone: boolean
  /** The suggestion for `turnId`, once it arrived. */
  text: null | string
}

export const EMPTY_PROMPT_SUGGESTION: PromptSuggestionTrack = {
  dismissed: false,
  text: null,
  turnDone: false,
  turnId: null
}

export const PROMPT_SUGGESTION_FRAME_TYPES: ReadonlySet<string> = new Set([
  'message.complete',
  'message.start',
  'prompt.suggestion'
])

type SuggestionFrame =
  | { payload?: { turn_id?: null | string }; type: 'message.start' }
  | { payload?: unknown; type: 'message.complete' }
  | { payload?: { text?: unknown; turn_id?: unknown }; type: 'prompt.suggestion' }

/** The track after one frame of the session's stream (frames of other types leave it unchanged). */
export function trackPromptSuggestion(track: PromptSuggestionTrack, frame: { payload?: unknown; type: string }): PromptSuggestionTrack {
  const event = frame as SuggestionFrame

  if (event.type === 'message.start') {
    const turnId = event.payload?.turn_id

    return { ...EMPTY_PROMPT_SUGGESTION, turnId: typeof turnId === 'string' && turnId ? turnId : null }
  }

  if (event.type === 'message.complete') {
    return track.turnDone ? track : { ...track, turnDone: true }
  }

  if (event.type === 'prompt.suggestion') {
    const { text, turn_id: turnId } = event.payload ?? {}

    if (typeof text !== 'string' || !text.trim() || track.turnId === null || turnId !== track.turnId || !track.turnDone) {
      return track
    }

    return { ...track, dismissed: false, text: text.trim() }
  }

  return track
}

/** Esc: hide the current suggestion until the next turn brings a new one. */
export function dismissPromptSuggestion(track: PromptSuggestionTrack): PromptSuggestionTrack {
  return track.text === null || track.dismissed ? track : { ...track, dismissed: true }
}

export interface ComposerSuggestionContext {
  /** An approval, clarify or other blocking prompt owns the composer. */
  blocked?: boolean
  /** The agent is working (a turn, compaction, a queued send in flight). */
  busy?: boolean
  /** Current text draft for match-as-you-type prefix completion; when omitted, `hasDraft` gates empty-only. */
  draft?: string
  /** Non-text draft (attachments/chips) when `draft` is supplied, or any draft when `draft` is omitted. */
  hasDraft: boolean
}

/** The remaining suffix of `suggestion` after `draft` (case-insensitive prefix match), or null. */
export function promptSuggestionSuffix(suggestion: string, draft: string): null | string {
  if (!draft) {
    return suggestion
  }

  if (draft.includes('\n') || draft.includes('\r') || draft.length >= suggestion.length) {
    return null
  }

  return suggestion.slice(0, draft.length).toLowerCase() === draft.toLowerCase() ? suggestion.slice(draft.length) : null
}

/** The ghost text (full suggestion on an empty draft, or remaining suffix on a matching prefix) to paint now, or null. */
export function offeredPromptSuggestion(track: PromptSuggestionTrack, composer: ComposerSuggestionContext): null | string {
  if (track.text === null || track.dismissed || !track.turnDone || composer.busy || composer.blocked) {
    return null
  }

  if (composer.draft !== undefined) {
    return composer.hasDraft ? null : promptSuggestionSuffix(track.text, composer.draft)
  }

  return composer.hasDraft ? null : track.text
}

export interface SuggestionKeyEvent {
  altKey?: boolean
  ctrlKey?: boolean
  isComposing?: boolean
  key: string
  metaKey?: boolean
  shiftKey?: boolean
}

/** Whether a key press accepts a painted suggestion: plain Tab, or Right arrow when the caret is
 *  at the end of the draft — never during IME composition or while a completion menu owns the keys. */
export function acceptsPromptSuggestion(
  event: SuggestionKeyEvent,
  { cursorAtEnd = true, menuOpen = false }: { cursorAtEnd?: boolean; menuOpen?: boolean } = {}
): boolean {
  if (menuOpen || event.isComposing || event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) {
    return false
  }

  return event.key === 'Tab' || (event.key === 'ArrowRight' && cursorAtEnd)
}
