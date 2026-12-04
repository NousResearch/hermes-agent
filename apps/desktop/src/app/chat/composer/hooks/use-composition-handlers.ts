import type { CompositionEvent } from 'react'

import { beginComposerComposition, noteComposerGesture } from '../rich-editor'

/** The editor's three composition handlers.
 *
 *  Kept out of the component because they are bookkeeping, not layout: the
 *  composition flag, the IME settle stamp the keydown gate reads (see
 *  composer-keys) and the empty-hint marker. `ChatBar` is at its code-health
 *  line cap, so the JSX only spreads `compositionProps`. */
export function useCompositionHandlers(args: {
  composingRef: { current: boolean }
  flushEditorToDraft: (editor: HTMLDivElement) => void
  lastCompositionEventAtRef: { current: number }
}) {
  const { composingRef, flushEditorToDraft, lastCompositionEventAtRef } = args

  return {
    onCompositionEnd: (event: CompositionEvent<HTMLDivElement>) => {
      composingRef.current = false
      lastCompositionEventAtRef.current = performance.now()
      noteComposerGesture(event.currentTarget)

      // The input events fired *during* composition were skipped (they carried
      // uncommitted preedit text), and Chromium does not reliably emit a trailing
      // input event after compositionend on Windows IMEs. Without this flush the
      // committed text never reaches composer state, so `hasComposerPayload`
      // stays false and the send button stays hidden (#39614).
      flushEditorToDraft(event.currentTarget)
    },
    onCompositionStart: (event: CompositionEvent<HTMLDivElement>) => {
      composingRef.current = true
      lastCompositionEventAtRef.current = performance.now()

      // Input events are skipped for the rest of the composition, so nothing else
      // would clear the empty marker until it ends — and the hint would sit
      // behind the preedit text the whole time (#75960).
      beginComposerComposition(event.currentTarget)
    },
    onCompositionUpdate: (event: CompositionEvent<HTMLDivElement>) => {
      // Re-assert rather than toggle: a keydown that arrived with `isComposing`
      // false can have cleared the flag mid-composition (see the self-heal in
      // composer-keys), and Chromium does not guarantee start→update ordering
      // across every IME. Each update also renews the settle window so a long
      // candidate list keeps its keys.
      composingRef.current = true
      lastCompositionEventAtRef.current = performance.now()
      beginComposerComposition(event.currentTarget)
    }
  }
}
