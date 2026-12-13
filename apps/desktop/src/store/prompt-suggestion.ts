import {
  dismissPromptSuggestion,
  EMPTY_PROMPT_SUGGESTION,
  PROMPT_SUGGESTION_FRAME_TYPES,
  type PromptSuggestionTrack,
  trackPromptSuggestion
} from '@hermes/shared/prompt-suggestion'
import { atom, computed } from 'nanostores'

// Keyed by runtime session id (what gateway events and the composer's `sessionId` both speak), so
// a suggestion never crosses into another chat or tile. Bounded so long runs do not leak closed ids.
export const $promptSuggestionTracks = atom<Record<string, PromptSuggestionTrack>>({})
const MAX_TRACKED_SESSIONS = 64

/** Feed one gateway frame of `sessionId`'s stream, in wire order. Other frame types are ignored. */
export function notePromptSuggestionFrame(
  sessionId: null | string | undefined,
  frame: { payload?: unknown; type: string }
): void {
  if (!sessionId || !PROMPT_SUGGESTION_FRAME_TYPES.has(frame.type)) {
    return
  }

  const tracks = $promptSuggestionTracks.get()
  const current = tracks[sessionId] ?? EMPTY_PROMPT_SUGGESTION
  const next = trackPromptSuggestion(current, frame)

  if (next !== current) {
    const updated = { ...tracks, [sessionId]: next }
    const keys = Object.keys(updated)

    if (keys.length > MAX_TRACKED_SESSIONS) {
      delete updated[keys[0]!]
    }

    $promptSuggestionTracks.set(updated)
  }
}

/** Esc: hide this session's suggestion until its next turn brings one. */
export function dismissSessionPromptSuggestion(sessionId: null | string | undefined): void {
  const tracks = $promptSuggestionTracks.get()
  const current = sessionId ? tracks[sessionId] : undefined

  if (!sessionId || !current) {
    return
  }

  const next = dismissPromptSuggestion(current)

  if (next !== current) {
    $promptSuggestionTracks.set({ ...tracks, [sessionId]: next })
  }
}

export function sessionPromptSuggestionTrack(sessionId: null | string | undefined) {
  return computed($promptSuggestionTracks, tracks => (sessionId && tracks[sessionId]) || EMPTY_PROMPT_SUGGESTION)
}
