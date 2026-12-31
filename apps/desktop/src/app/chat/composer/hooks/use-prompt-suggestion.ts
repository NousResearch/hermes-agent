import { useAuiState } from '@assistant-ui/react'
import { acceptsPromptSuggestion, offeredPromptSuggestion, promptSuggestionSuffix } from '@hermes/shared/prompt-suggestion'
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
  /** Current plain-text draft that `text` completes ('' on an empty composer). */
  draft: string
  /** Overrides for the editor's placeholder attributes while an empty-composer suggestion is painted. */
  editorProps: { 'aria-placeholder'?: string; 'data-placeholder'?: string; 'data-prompt-suggestion'?: '' }
  /** Full suggestion when `draft` is empty, or remaining suffix when `draft` matches its prefix. */
  text: null | string
  /** Runs ahead of the editor's own key handler: Tab / Right arrow accept, Esc dismisses; every
   *  other key, and every key while nothing is painted, reaches `handler` untouched. */
  withKeys: (handler: (event: KeyboardEvent<HTMLDivElement>) => void) => (event: KeyboardEvent<HTMLDivElement>) => void
}

const plainKey = (event: KeyboardEvent) =>
  !event.altKey && !event.ctrlKey && !event.metaKey && !event.shiftKey && !event.nativeEvent.isComposing

function isCaretAtEnd(editor: HTMLDivElement | null, liveDraft: string): boolean {
  if (!liveDraft) {
    return true
  }

  if (!editor || typeof window === 'undefined' || typeof document === 'undefined') {
    return false
  }

  const sel = window.getSelection()

  if (!sel || sel.rangeCount === 0 || !sel.isCollapsed || !editor.contains(sel.focusNode)) {
    return false
  }

  const tail = document.createRange()

  tail.selectNodeContents(editor)
  tail.setStart(sel.focusNode!, sel.focusOffset)

  return tail.toString().length === 0
}

/** The gateway's next-prompt suggestion for this composer's session, painted as placeholder or inline suffix. */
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
  const draft = useAuiState(s => s.composer.text)
  const text = offeredPromptSuggestion(track, { blocked, busy, draft, hasDraft: attachmentCount > 0 })

  // The store's text lags a fast keystroke by a frame; the live editor is the truth here.
  const liveState = () => {
    if (!text) {
      return null
    }

    const live = liveComposerDraft(editorRef.current, draftRef.current ?? '')
    const suffix = promptSuggestionSuffix(draft + text, live)

    return suffix ? { live, suffix } : null
  }

  const accept = () => {
    const state = liveState()

    if (state) {
      recordUndoPoint()
      insertText(state.suffix)
    }
  }

  const consumeKey = (event: KeyboardEvent<HTMLDivElement>): boolean => {
    const state = liveState()

    if (!state) {
      return false
    }

    if (event.key === 'Escape' && plainKey(event)) {
      event.preventDefault()
      dismissSessionPromptSuggestion(sessionId)

      return true
    }

    const { altKey, ctrlKey, key, metaKey, shiftKey } = event
    const isComposing = event.nativeEvent.isComposing
    const cursorAtEnd = isCaretAtEnd(editorRef.current, state.live)

    if (!acceptsPromptSuggestion({ altKey, ctrlKey, isComposing, key, metaKey, shiftKey }, { cursorAtEnd, menuOpen })) {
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

  const editorProps: PromptSuggestion['editorProps'] =
    text && !draft ? { 'aria-placeholder': text, 'data-placeholder': text, 'data-prompt-suggestion': '' } : {}

  return { accept, draft, editorProps, text, withKeys }
}
