import { type RefObject, useRef } from 'react'

import { isElementInHiddenPane } from '@/components/pane-shell/pane-visibility'
import { useI18n } from '@/i18n'
import type { ComposerAttachment } from '@/store/composer'
import { notifyError } from '@/store/notifications'

import { pastedTextOwner } from '../pasted-text-source'
import { composerPlainText } from '../rich-editor'
import { useComposerScope } from '../scope'

interface RestorePastedTextArgs {
  activeQueueSessionKeyRef: RefObject<string | null>
  draftScopeRef: RefObject<string | null>
  editorRef: RefObject<HTMLDivElement | null>
  inputDisabled: boolean
  queueEditRef: RefObject<unknown>
  loadIntoComposer: (text: string, attachments: ComposerAttachment[]) => void
  focusInput: () => void
}

/** Restore only a generated paste occurrence still owned by the initiating draft. */
export function useRestorePastedText({
  activeQueueSessionKeyRef,
  draftScopeRef,
  editorRef,
  inputDisabled,
  queueEditRef,
  loadIntoComposer,
  focusInput
}: RestorePastedTextArgs) {
  const { t } = useI18n()
  const { attachments } = useComposerScope()
  const current = useRef({ key: activeQueueSessionKeyRef.current, epoch: 0, disabled: inputDisabled })
  if (current.current.key !== activeQueueSessionKeyRef.current) {
    current.current = { key: activeQueueSessionKeyRef.current, epoch: current.current.epoch + 1, disabled: inputDisabled }
  }
  current.current.disabled = inputDisabled
  const pending = useRef(new Set<string | ComposerAttachment>())

  return async (attachment: ComposerAttachment) => {
    const editor = editorRef.current
    const sessionKey = activeQueueSessionKeyRef.current
    const epoch = current.current.epoch
    const queueEdit = queueEditRef.current
    const path = attachment.pastedTextPath
    const occurrence = attachment.occurrenceId ?? attachment
    const owner = attachment.pastedTextOwner
    const sourceStillCurrent = () => {
      const activeOwner = pastedTextOwner()
      return owner
        ? activeOwner?.connectionId === owner.connectionId && activeOwner?.profile === owner.profile
        : activeOwner === undefined
    }
    const draftStillCurrent = () =>
      current.current.epoch === epoch &&
      activeQueueSessionKeyRef.current === sessionKey &&
      draftScopeRef.current === sessionKey &&
      queueEditRef.current === queueEdit &&
      editorRef.current === editor &&
      editor?.isConnected &&
      !isElementInHiddenPane(editor) &&
      !current.current.disabled

    if (!editor || !path || !draftStillCurrent() || pending.current.has(occurrence)) {
      return
    }

    pending.current.add(occurrence)

    try {
      // The browser bridge reads through the active connection/profile. Never
      // resolve a staged paste against a different owner or agent working directory.
      if (!sourceStillCurrent()) {
        throw new Error(t.composer.pasteTextIncomplete)
      }
      const result = await window.hermesDesktop?.readFileText(path, { full: true })
      const live = attachments.$attachments.get()
      const index = live.findIndex(item =>
        attachment.occurrenceId === undefined
          ? item === attachment
          : item.id === attachment.id && item.occurrenceId === attachment.occurrenceId
      )

      if (index < 0 || !draftStillCurrent() || !sourceStillCurrent()) {
        return
      }
      if (!result || !('text' in result) || result.binary || result.truncated || !result.text.trim()) {
        throw new Error(t.composer.pasteTextIncomplete)
      }

      // Read after the await: edits while loading must survive.
      const draft = composerPlainText(editor)
      const separator = draft && !draft.endsWith('\n') ? '\n\n' : ''
      loadIntoComposer(`${draft}${separator}${result.text}`, live.filter((_, i) => i !== index))
      focusInput()
    } catch (error) {
      if (draftStillCurrent()) {
        notifyError(error, t.composer.pasteTextRestoreFailed)
      }
    } finally {
      pending.current.delete(occurrence)
    }
  }
}
