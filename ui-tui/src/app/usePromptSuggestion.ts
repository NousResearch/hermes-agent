import { useStore } from '@nanostores/react'

import type { ComposerState, UiState } from './interfaces.js'
import { $isBlocked } from './overlayStore.js'
import { $promptSuggestion, paintedPromptSuggestion } from './promptSuggestionStore.js'
import { composerHasDraft } from './useInputHandlers.js'

/** The ghost the composer paints now, or null: one answer for the view and for the keys that act on it. */
export function usePromptSuggestion(ui: UiState, composer: ComposerState, voiceBusy: boolean): null | string {
  const state = useStore($promptSuggestion)
  const blocked = useStore($isBlocked)

  return paintedPromptSuggestion(state, {
    blocked: blocked || composer.queueEditIdx !== null || voiceBusy,
    busy: ui.busy || ui.compacting,
    hasDraft: composerHasDraft(composer),
    sid: ui.sid
  })
}
