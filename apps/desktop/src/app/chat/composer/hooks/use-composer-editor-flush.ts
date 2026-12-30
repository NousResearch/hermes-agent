import { type RefObject, useEffect, useRef } from 'react'

export function useComposerEditorFlush(
  syncDraftFromEditor: (typing: boolean, editor: HTMLDivElement) => string,
  refreshTrigger: () => void,
  editorRevisionRef: RefObject<number>
) {
  const flushRafRef = useRef<number | undefined>(undefined)

  const cancelScheduledFlush = () => {
    if (flushRafRef.current !== undefined) {
      window.cancelAnimationFrame(flushRafRef.current)
      flushRafRef.current = undefined
    }
  }

  // An IME commit is typing: with a Pinyin, Kana or Hangul keyboard every word or syllable ends in
  // one. The draft takes the committed text now; the transcript-wide store write waits for the same
  // typing pause as plain keys, unless the text crosses an edge (first character, `?`, `/`).
  const flushCompositionToDraft = (editor: HTMLDivElement) => {
    cancelScheduledFlush()
    syncDraftFromEditor(true, editor)
    window.setTimeout(refreshTrigger, 0)
  }

  const flushEditorToDraft = (editor: HTMLDivElement, typing = false) => {
    cancelScheduledFlush()

    syncDraftFromEditor(typing, editor)

    // Coalesced input/paste flushes (`typing === true`) already run inside rAF
    // after the browser updated the DOM and caret; avoid adding an extra
    // macrotask before opening `/` or `@` completions.
    if (typing) {
      refreshTrigger()
    } else {
      window.setTimeout(refreshTrigger, 0)
    }
  }

  // Coalesce the high-frequency input/paste flushes to one per frame. Immediate
  // paths (Enter/keydown, submit) keep calling
  // flushEditorToDraft directly, which cancels any pending coalesced run first.
  const scheduleFlushEditorToDraft = (editor: HTMLDivElement) => {
    // A receipt can arrive before the next frame, even after an edit back to the same text.
    editorRevisionRef.current += 1
    if (flushRafRef.current !== undefined) {
      return
    }

    flushRafRef.current = window.requestAnimationFrame(() => {
      flushRafRef.current = undefined
      flushEditorToDraft(editor, true)
    })
  }

  useEffect(
    () => () => {
      if (flushRafRef.current !== undefined) {
        window.cancelAnimationFrame(flushRafRef.current)
      }
    },
    []
  )

  return { flushCompositionToDraft, flushEditorToDraft, scheduleFlushEditorToDraft }
}
