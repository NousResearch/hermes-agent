import { useAuiState } from '@assistant-ui/react'
import { acceptsPromptSuggestion, offeredPromptSuggestion } from '@hermes/shared/prompt-suggestion'
import { useStore } from '@nanostores/react'
import { type KeyboardEvent, type RefObject, useMemo } from 'react'

import { dismissSessionPromptSuggestion, sessionPromptSuggestionTrack } from '@/store/prompt-suggestion'

import { liveComposerDraft } from '../composer-utils'

interface UsePromptSuggestionOptions {
  attachmentCount: number
  /** Any prompt, picker, dictation or disabled state that owns the composer right now. */
  blocked: boolean
  busy: boolean
  draftRef: RefObject<string>
  editorRef: RefObject<HTMLDivElement | null>
  /** The draft engine's insert: on an empty draft it becomes the text, caret at its end. */
  insertText: (text: string) => void
  /** A completion menu owns Tab and the arrows. */
  menuOpen: boolean
  recordUndoPoint: () => void
  sessionId: null | string | undefined
}

export interface PromptSuggestion {
  accept: () => void
  /** Dismiss the current turn's suggestion until the next turn arrives. */
  dismiss: () => void
  /** Overrides for the editor's placeholder attributes while an empty-composer suggestion is painted. */
  editorProps: { 'aria-placeholder'?: string; 'data-placeholder'?: string; 'data-prompt-suggestion'?: '' }
  /** Active turn suggestion eligible for inline match-as-you-type completion via HistoryGhost. */
  inlineOffer: null | string
  /** Empty-composer placeholder text, or null once the composer holds a draft. */
  text: null | string
  /** Runs ahead of the editor's own key handler: Tab / Right arrow accept, Esc dismisses; every
   *  other key, and every key while nothing is painted, reaches `handler` untouched. */
  withKeys: (handler: (event: KeyboardEvent<HTMLDivElement>) => void) => (event: KeyboardEvent<HTMLDivElement>) => void
}

const plainKey = (event: KeyboardEvent) =>
  !event.altKey && !event.ctrlKey && !event.metaKey && !event.shiftKey && !event.nativeEvent.isComposing

/** The gateway's next-prompt suggestion for this composer's session: empty-composer placeholder
 *  plus the priority offer passed to HistoryGhost for match-as-you-type inline completion. */
export function usePromptSuggestion({
  attachmentCount,
  blocked,
  busy,
  draftRef,
  editorRef,
  insertText,
  menuOpen,
  recordUndoPoint,
  sessionId
}: UsePromptSuggestionOptions): PromptSuggestion {
  const track = useStore(useMemo(() => sessionPromptSuggestionTrack(sessionId), [sessionId]))
  // Any character hides the empty-composer placeholder; HistoryGhost takes over inline suffix completion.
  const hasText = useAuiState(s => s.composer.text.length > 0)
  const inlineOffer = offeredPromptSuggestion(track, { blocked, busy, hasDraft: attachmentCount > 0 })
  const text = hasText ? null : inlineOffer

  // The store's text lags a fast keystroke by a frame; the live editor is the truth here.
  const painted = () => Boolean(text) && !liveComposerDraft(editorRef.current, draftRef.current ?? '').trim()

  const dismiss = () => dismissSessionPromptSuggestion(sessionId)

  const accept = () => {
    if (text && painted()) {
      recordUndoPoint()
      insertText(text)
    }
  }

  const consumeKey = (event: KeyboardEvent<HTMLDivElement>): boolean => {
    if (!painted()) {
      return false
    }

    if (event.key === 'Escape' && plainKey(event)) {
      event.preventDefault()
      dismiss()

      return true
    }

    const { altKey, ctrlKey, key, metaKey, shiftKey } = event
    const isComposing = event.nativeEvent.isComposing

    if (!acceptsPromptSuggestion({ altKey, ctrlKey, isComposing, key, metaKey, shiftKey }, { menuOpen })) {
      return false
    }

    event.preventDefault()
    accept()

    return true
  }

  const withKeys: PromptSuggestion['withKeys'] = handler => event => {
    if (!consumeKey(event)) {
      handler(event)
    }
  }

  const editorProps: PromptSuggestion['editorProps'] = text
    ? { 'aria-placeholder': text, 'data-placeholder': text, 'data-prompt-suggestion': '' }
    : {}

  return { accept, dismiss, editorProps, inlineOffer, text, withKeys }
}
