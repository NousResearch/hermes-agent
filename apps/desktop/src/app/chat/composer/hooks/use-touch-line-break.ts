import { type RefObject, useEffect } from 'react'

import { insertComposerLineBreak } from '../rich-editor'

interface TouchLineBreakArgs {
  editorRef: RefObject<HTMLDivElement | null>
  flush: (editor: HTMLDivElement) => unknown
  recordUndoPoint: () => void
  touch: boolean
}

/** On touch the keydown handlers leave Return alone (`returnSends`), and the
 *  break lands here, when the browser is about to insert its own. `beforeinput`
 *  comes after the keyboard has committed the word it was composing, so the break
 *  never splits that word. React's `onBeforeInput` does not see this event. */
export function useTouchLineBreak({ editorRef, flush, recordUndoPoint, touch }: TouchLineBreakArgs) {
  useEffect(() => {
    const editor = editorRef.current

    if (!touch || !editor) {
      return
    }

    const onBeforeInput = (event: InputEvent) => {
      if (event.inputType !== 'insertParagraph' && event.inputType !== 'insertLineBreak') {
        return
      }

      event.preventDefault()
      recordUndoPoint()
      insertComposerLineBreak(editor)
      flush(editor)
    }

    editor.addEventListener('beforeinput', onBeforeInput)

    return () => editor.removeEventListener('beforeinput', onBeforeInput)
  })
}
