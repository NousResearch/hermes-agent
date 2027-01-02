import type { Key } from '@hermes/ink'
import type { AnyGatewayEvent } from '@hermes/shared/gateway-types'
import {
  acceptsPromptSuggestion,
  dismissPromptSuggestion,
  EMPTY_PROMPT_SUGGESTION,
  offeredPromptSuggestion,
  PROMPT_SUGGESTION_FRAME_TYPES,
  promptSuggestionSuffix,
  type PromptSuggestionTrack,
  trackPromptSuggestion
} from '@hermes/shared/prompt-suggestion'
import { atom } from 'nanostores'

// The gateway's next-prompt suggestion for one session (`prompt.suggestion`), applied through the
// shared client rule. Keyed by session so a suggestion never paints in another session's composer.
export interface PromptSuggestionState {
  sid: null | string
  track: PromptSuggestionTrack
}

const EMPTY: PromptSuggestionState = { sid: null, track: EMPTY_PROMPT_SUGGESTION }

export const $promptSuggestion = atom<PromptSuggestionState>(EMPTY)

export const resetPromptSuggestion = () => $promptSuggestion.set(EMPTY)

/** Feed one session frame, in wire order; a frame for another session starts a fresh track. */
export function notePromptSuggestionFrame(ev: AnyGatewayEvent, currentSid: null | string): void {
  if (!PROMPT_SUGGESTION_FRAME_TYPES.has(ev.type)) {
    return
  }

  const sid = ev.session_id || currentSid
  const prev = $promptSuggestion.get()
  const track = trackPromptSuggestion(prev.sid === sid ? prev.track : EMPTY_PROMPT_SUGGESTION, ev)

  if (prev.sid !== sid || track !== prev.track) {
    $promptSuggestion.set({ sid, track })
  }
}

export interface ComposerSuggestionInputs {
  blocked: boolean
  busy: boolean
  draft?: string
  hasDraft: boolean
  sid: null | string
}

/** The ghost text the composer paints now, or null. */
export const paintedPromptSuggestion = (state: PromptSuggestionState, composer: ComposerSuggestionInputs) =>
  composer.sid && state.sid === composer.sid ? offeredPromptSuggestion(state.track, composer) : null

/** Esc over a painted suggestion: hide it until the next turn's. */
export function dismissPaintedPromptSuggestion(): void {
  const prev = $promptSuggestion.get()
  const track = dismissPromptSuggestion(prev.track)

  if (track !== prev.track) {
    $promptSuggestion.set({ ...prev, track })
  }
}

/**
 * A key over a painted ghost (empty composer or matching prefix). Tab / Right arrow (at end of
 * draft) make it the draft, never a send, and report true. Esc hides it and reports false, so Esc
 * still does its own job: Esc Esc keeps opening backtrack.
 */
export function handlePromptSuggestionKey(
  key: Key,
  suggestion: null | string | undefined,
  menuOpen: boolean,
  setInput: (text: string) => void,
  liveDraft = '',
  renderedDraft = '',
  cursorAtEnd = true,
  canPaintSuffix?: (draft: string, suffix: string) => boolean,
  onFeedback?: (action: 'accept' | 'dismiss', text: string) => void
): boolean {
  if (!suggestion) {
    return false
  }

  const fullText = renderedDraft + suggestion
  const suffix = promptSuggestionSuffix(fullText, liveDraft)

  if (!suffix) {
    return false
  }

  // On a non-empty draft, only act when the inline suffix is actually painted at the live caret.
  if (liveDraft.length > 0 && canPaintSuffix && !canPaintSuffix(liveDraft, suffix)) {
    return false
  }

  if (key.escape) {
    dismissPaintedPromptSuggestion()
    onFeedback?.('dismiss', fullText)

    return false
  }

  const name = key.tab ? 'Tab' : key.rightArrow ? 'ArrowRight' : ''
  const keyEvent = { altKey: key.meta, ctrlKey: key.ctrl, key: name, metaKey: key.super, shiftKey: key.shift }

  if (!acceptsPromptSuggestion(keyEvent, { cursorAtEnd, menuOpen })) {
    return false
  }

  setInput(liveDraft + suffix)
  onFeedback?.('accept', fullText)

  return true
}
