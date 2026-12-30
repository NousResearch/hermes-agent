import { type ReactNode, type RefObject, useRef, useState } from 'react'
import { flushSync } from 'react-dom'

import type { CodeEditorApi } from '@/components/chat/code-editor'
import { ConfirmDialog } from '@/components/ui/confirm-dialog'
import { useI18n } from '@/i18n'

interface DiscardChangesDialogProps {
  /** What holds the edits: a file or document name. */
  label: string
  onClose: () => void
  onDiscard: () => void
  open: boolean
}

/** "Discard unsaved changes?", the one question asked before editor text is thrown away. */
export function DiscardChangesDialog({ label, onClose, onDiscard, open }: DiscardChangesDialogProps) {
  const { t } = useI18n()

  return (
    <ConfirmDialog
      confirmLabel={t.previewDraft.discardConfirm}
      description={t.previewDraft.discardBody(label)}
      destructive
      dismissOnConfirm
      onClose={onClose}
      onConfirm={onDiscard}
      open={open}
      safeDefault
      title={t.previewDraft.discardTitle}
    />
  )
}

interface DiscardQuestionOptions {
  /** An editor is on screen. A question left over from one that went away is dropped. */
  active: boolean
  editorApi: RefObject<CodeEditorApi | null>
  isDirty: () => boolean
  label: string
  /** Closes the editor. Runs at once when nothing is unsaved. */
  onDiscard: () => void
}

/** For a host whose controls can take an editor away: `requestClose` closes it, `askFirst` does something
 *  else that ends the edit (another file, the page). Both ask when text would be lost. Render `question` inside the host's own dialog, if it has one, so it stacks above it. */
export function useDiscardQuestion({ active, editorApi, isDirty, label, onDiscard }: DiscardQuestionOptions): {
  askFirst: (leave: () => void) => void
  question: ReactNode
  requestClose: () => void
} {
  const [asking, setAsking] = useState(false)
  const leaveRef = useRef(onDiscard)

  if (asking && !active) {
    setAsking(false)
  }

  // The dialog traps focus for as long as it is open, so it has to be closed before the caret can go back.
  const keepEditing = () => {
    flushSync(() => setAsking(false))
    editorApi.current?.focus()
  }

  const askFirst = (leave: () => void) => {
    if (isDirty()) {
      leaveRef.current = leave
      setAsking(true)
    } else {
      leave()
    }
  }

  return {
    askFirst,
    question: (
      <DiscardChangesDialog
        label={label}
        onClose={keepEditing}
        onDiscard={() => leaveRef.current()}
        open={asking && active}
      />
    ),
    requestClose: () => askFirst(onDiscard)
  }
}
