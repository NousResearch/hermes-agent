import { type RefObject, useRef } from 'react'

import type { CodeEditorApi } from '@/components/chat/code-editor'
import { useDiscardQuestion } from '@/components/chat/discard-changes'
import { previewDraft } from '@/store/preview-edit'

interface LeaveEditOptions {
  editing: boolean
  editorApi: RefObject<CodeEditorApi | null>
  label: string
  savingRef: RefObject<boolean>
  tabId: string
}

/** Escape and Cancel in the file editor. They ask what closing the tab asks, on the same test: this tab
 *  holds an unsaved draft. While a save is being written nobody knows yet whether the text is safe, so
 *  they wait for its answer: a failed save keeps the editor and its text, a good one closes it. */
export function useLeaveEdit({ editing, editorApi, label, savingRef, tabId }: LeaveEditOptions, leave: () => void) {
  const waitingRef = useRef(false)
  // The file can change on disk while the question is open; Discard then has to load the new text.
  const leaveRef = useRef(leave)
  leaveRef.current = leave

  const { question, requestClose } = useDiscardQuestion({
    active: editing,
    editorApi,
    isDirty: () => Boolean(previewDraft(tabId)),
    label,
    onDiscard: () => leaveRef.current()
  })

  return {
    question,
    requestLeave: () => {
      if (savingRef.current) {
        waitingRef.current = true
      } else {
        requestClose()
      }
    },
    /** `stillOpen`: the save landed and its editor is still on screen. */
    saveAnswered: (stillOpen: boolean) => {
      if (waitingRef.current && stillOpen) {
        requestClose()
      }

      waitingRef.current = false
    },
    /** Typing on takes the wish to leave back. */
    typedOn: (text: string) => {
      waitingRef.current = false

      return text
    }
  }
}
