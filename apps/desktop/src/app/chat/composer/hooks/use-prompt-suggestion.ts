import { useAuiState } from '@assistant-ui/react'
import { acceptsPromptSuggestion, offeredPromptSuggestion } from '@hermes/shared/prompt-suggestion'
import { useStore } from '@nanostores/react'
import { type KeyboardEvent, type RefObject, useMemo } from 'react'

import { dismissSessionPromptSuggestion, sessionPromptSuggestionTrack } from '@/store/prompt-suggestion'

import { liveComposerDraft } from '../composer-utils'

/** What else may own the composer right now; any one of them keeps the ghost away. */
export interface PromptSuggestionOwners {
  awaitingInput: boolean
  blockingPrompt: boolean
  compacting: boolean
  dictating: boolean
  inputDisabled: boolean
  queueEditing: boolean
  sessionLoading: boolean
  voiceConversation: boolean
}

interface UsePromptSuggestionOptions {
  attachmentCount: number
  busy: boolean
  draftRef: RefObject<string>
  editorRef: RefObject<HTMLDivElement | null>
  /** The draft engine's insert: on an empty draft it becomes the text, caret at its end. */
  insertText: (text: string) => void
  /** A completion menu owns Tab and the arrows. */
  menuOpen: boolean
  owners: PromptSuggestionOwners
  recordUndoPoint: () => void
  sessionId: null | string | undefined
}

export interface PromptSuggestion {
  accept: () => void
  /** Overrides for the editor's placeholder attributes while a suggestion is painted. */
  editorProps: { 'aria-placeholder'?: string; 'data-placeholder'?: string; 'data-prompt-suggestion'?: '' }
  text: null | string
  /** Runs ahead of the editor's own key handler: Tab / Right arrow accept, Esc dismisses; every
   *  other key, and every key while nothing is painted, reaches `handler` untouched. */
  withKeys: (handler: (event: KeyboardEvent<HTMLDivElement>) => void) => (event: KeyboardEvent<HTMLDivElement>) => void
}

const plainKey = (event: KeyboardEvent) =>
  !event.altKey && !event.ctrlKey && !event.metaKey && !event.shiftKey && !event.nativeEvent.isComposing

/** The gateway's next-prompt suggestion for this composer's session, painted as its placeholder. */
export function usePromptSuggestion({
  attachmentCount,
  busy,
  draftRef,
  editorRef,
  insertText,
  menuOpen,
  owners,
  recordUndoPoint,
  sessionId
}: UsePromptSuggestionOptions): PromptSuggestion {
  const track = useStore(useMemo(() => sessionPromptSuggestionTrack(sessionId), [sessionId]))
  // Any character hides it, whitespace included: the ghost is for an empty composer only.
  const hasText = useAuiState(s => s.composer.text.length > 0)
  const blocked = Object.values(owners).some(Boolean)
  const text = offeredPromptSuggestion(track, { blocked, busy, hasDraft: hasText || attachmentCount > 0 })

  // The store's text lags a fast keystroke by a frame; the live editor is the truth here.
  const painted = () => Boolean(text) && !liveComposerDraft(editorRef.current, draftRef.current ?? '').trim()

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
      dismissSessionPromptSuggestion(sessionId)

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

  return { accept, editorProps, text, withKeys }
}
