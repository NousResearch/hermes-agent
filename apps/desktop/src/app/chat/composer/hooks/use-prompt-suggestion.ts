import { useAuiState } from '@assistant-ui/react'
import { acceptsPromptSuggestion, offeredPromptSuggestion } from '@hermes/shared/prompt-suggestion'
import { useStore } from '@nanostores/react'
import { type KeyboardEvent, type RefObject, useMemo } from 'react'

import { isImeComposing } from '@/lib/ime'
import { dismissSessionPromptSuggestion, sessionPromptSuggestionTrack } from '@/store/prompt-suggestion'

import { liveComposerDraft } from '../composer-utils'

import { predictionTurnReady, usePredictionCycle } from './use-prediction-cycle'

interface UsePromptSuggestionOptions {
  attachmentCount: number
  /** Any prompt, picker, dictation or disabled state that owns the composer right now. */
  blocked: boolean
  busy: boolean
  composingRef: RefObject<boolean>
  draftRef: RefObject<string>
  editorRef: RefObject<HTMLDivElement | null>
  /** The draft engine's insert: on an empty draft it becomes the text, caret at its end. */
  insertText: (text: string) => void
  /** A completion menu owns Tab and the arrows. */
  menuOpen: boolean
  paintDraft: (text: string, focus: boolean) => void
  recordUndoPoint: () => void
  sessionId: null | string | undefined
}

export interface PromptSuggestion {
  accept: () => void
  cycling: boolean
  /** Overrides for the editor's placeholder attributes while a suggestion is painted. */
  editorProps: { 'aria-placeholder'?: string; 'data-placeholder'?: string; 'data-prompt-suggestion'?: '' }
  text: null | string
  /** Tab / Right accept the ghost. Only an untouched multi-choice fill keeps Tab. */
  withKeys: (handler: (event: KeyboardEvent<HTMLDivElement>) => void) => (event: KeyboardEvent<HTMLDivElement>) => void
}

/** The gateway's next-prompt suggestion for this composer's session, painted as its placeholder. */
export function usePromptSuggestion({
  attachmentCount,
  blocked,
  busy,
  composingRef,
  draftRef,
  editorRef,
  insertText,
  menuOpen,
  paintDraft,
  recordUndoPoint,
  sessionId
}: UsePromptSuggestionOptions): PromptSuggestion {
  const source = useMemo(() => sessionPromptSuggestionTrack(sessionId), [sessionId])
  const track = useStore(source)
  // Any character hides it, whitespace included: the ghost is for an empty composer only.
  const hasText = useAuiState(s => s.composer.text.length > 0)
  const cycle = usePredictionCycle({
    composingRef,
    draftRef,
    editorRef,
    enabled: !blocked && !busy && !menuOpen && !attachmentCount && predictionTurnReady(track),
    paintDraft,
    sessionId,
    track: source,
    turnId: track.turnId
  })
  const native = offeredPromptSuggestion(track, { blocked, busy, hasDraft: hasText || attachmentCount > 0 })
  const text = native ?? (hasText ? null : cycle.fallback)

  // The store's text lags a fast keystroke by a frame; the live editor is the truth here.
  const painted = () =>
    Boolean(text) &&
    (native ? track === source.get() : cycle.stillOffered()) &&
    !draftRef.current &&
    !liveComposerDraft(editorRef.current, '')

  const accept = () => {
    if (text && painted()) {
      recordUndoPoint()
      insertText(text)
      cycle.accept(text)
    }
  }

  const consumeKey = (event: KeyboardEvent<HTMLDivElement>): boolean => {
    if (
      event.defaultPrevented ||
      isImeComposing(event) ||
      composingRef.current ||
      menuOpen ||
      event.altKey ||
      event.ctrlKey ||
      event.metaKey
    ) {
      cycle.release()
      return false
    }
    if (cycle.consume(event)) {
      return true
    }
    if (!painted()) {
      return false
    }

    if (event.key === 'Escape' && !event.shiftKey) {
      event.preventDefault()
      cycle.dismiss()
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

  return { accept, cycling: cycle.cycling, editorProps, text, withKeys }
}
