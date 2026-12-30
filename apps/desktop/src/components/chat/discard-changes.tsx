import { type ReactNode, type RefObject, useState } from 'react'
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

/** For a host that closes its editor on Escape or Cancel: `requestClose` asks first when text would be
 *  lost. Render `question` inside the host's own dialog, if it has one, so it stacks above it. */
export function useDiscardQuestion({ active, editorApi, isDirty, label, onDiscard }: DiscardQuestionOptions): {
  question: ReactNode
  requestClose: () => void
} {
  const [asking, setAsking] = useState(false)

  if (asking && !active) {
    setAsking(false)
  }

  // The dialog traps focus for as long as it is open, so it has to be closed before the caret can go back.
  const keepEditing = () => {
    flushSync(() => setAsking(false))
    editorApi.current?.focus()
  }

  return {
    question: <DiscardChangesDialog label={label} onClose={keepEditing} onDiscard={onDiscard} open={asking && active} />,
    requestClose: () => (isDirty() ? setAsking(true) : onDiscard())
  }
}
