import { type DragEvent, type RefObject, useCallback, useEffect, useState } from 'react'

import type { Translations } from '@/i18n'
import {
  type QuickComposerEvent,
  type QuickComposerState,
  quickEntryBusy,
  quickEntryCanStageFile,
  type QuickEntryFileAttachment,
  sameQuickEntryRecipient
} from '@/store/quick-entry'

import { QUICK_ENTRY_SMALL_BUTTON_STYLE } from './quick-entry-window-picker'

/**
 * Files dropped on Quick Entry. A drop only stages the file's local path in
 * main: nothing is uploaded until Enter, and the chip can be removed or the
 * window dismissed first without anything leaving this computer.
 */
export function useQuickEntryFiles(
  state: QuickComposerState,
  dispatch: (event: QuickComposerEvent) => void,
  copy: Translations['settings']['quickEntry'],
  inputRef: RefObject<HTMLInputElement | null>,
  // The composer's own synchronous state ref (written in dispatch), so a stage
  // that resolves late reads the target as it is now, not as it was at drop.
  stateRef: RefObject<QuickComposerState>
) {
  const [fileError, setFileError] = useState<null | string>(null)
  useEffect(() => {
    if (!state.visible || state.files.length) {
      setFileError(null)
    }
  }, [state.visible, state.files.length])


  const stageFiles = useCallback(
    async (files: File[]) => {
      const api = window.hermesDesktop
      // A stage still in flight when the window is dismissed and summoned again
      // must not land as a chip in the new summon: its generation moved on.
      const owner = stateRef.current.generation
      const recipient = stateRef.current.recipient ?? stateRef.current.current
      const canStage = () =>
        quickEntryCanStageFile(stateRef.current) && sameQuickEntryRecipient(recipient, stateRef.current.current)

      // Send waits until the whole drop has settled (staged or refused).
      dispatch({ delta: 1, generation: owner, type: 'staging' })

      try {
        for (const file of files) {
          // A drop never changes where the prompt goes. With a picked or new
          // chat selected the file is refused, and the selection stays.
          if (!canStage()) {
            setFileError(copy.fileTargetLocked.replace('{file}', file.name || '?'))
            continue
          }

          const filePath = api?.getPathForFile?.(file) ?? ''
          const staged = filePath ? await api?.quickEntry?.stageFile?.(filePath).catch(() => null) : null

          if (stateRef.current.generation !== owner) {
            if (staged) {
              void api?.quickEntry?.releaseFile?.(staged.id)
            }

            return
          }

          if (!staged) {
            setFileError(copy.fileUnavailable.replace('{file}', file.name || '?'))
          } else if (canStage()) {
            dispatch({ file: staged, generation: owner, type: 'file' })
          } else {
            void api?.quickEntry?.releaseFile?.(staged.id)
            setFileError(copy.fileTargetLocked.replace('{file}', file.name || '?'))
          }
        }
      } finally {
        dispatch({ delta: -1, generation: owner, type: 'staging' })
      }

      requestAnimationFrame(() => inputRef.current?.focus())
    },
    [copy, dispatch, inputRef, stateRef]
  )

  return {
    fileError,
    onDrop: (event: DragEvent) => {
      event.preventDefault()

      if (state.connected && !quickEntryBusy(state)) {
        void stageFiles(Array.from(event.dataTransfer.files))
      }
    },
    removeFile: (id: string) => dispatch({ id, type: 'file-remove' })
  }
}

/** Staged files get their own row, so a long chat name in the target row can
 *  never squeeze them: one line high (the window has a fixed size), scrolling
 *  sideways, every chip keeping its name and its remove button. */
export function QuickEntryFileChips({
  busy,
  files,
  hidden,
  onRemove,
  recipient,
  removeLabel
}: {
  busy: boolean
  files: QuickEntryFileAttachment[]
  hidden: boolean
  onRemove: (id: string) => void
  recipient: null | string
  removeLabel: string
}) {
  return (
    <div
      data-slot="quick-entry-files"
      style={{
        alignItems: 'center',
        display: hidden ? 'none' : 'flex',
        flexWrap: 'nowrap',
        gap: 8,
        maxWidth: '100%',
        minWidth: 0,
        overflowX: 'auto',
        overflowY: 'hidden'
      }}
    >
      {recipient && (
        <span
          data-slot="quick-entry-recipient"
          style={{
            color: 'var(--muted-foreground, #8a8a8a)',
            flexShrink: 0,
            fontSize: 11,
            maxWidth: 220,
            overflow: 'hidden',
            textOverflow: 'ellipsis',
            whiteSpace: 'nowrap'
          }}
          title={recipient}
        >
          {recipient}
        </span>
      )}
      {files.map(file => (
        <span
          data-slot="quick-entry-file"
          key={file.id}
          style={{ alignItems: 'center', display: 'flex', flexShrink: 0, gap: 4, maxWidth: 180 }}
          title={file.label}
        >
          <span
            style={{
              color: 'var(--foreground, #eee)',
              fontSize: 11,
              minWidth: 0,
              overflow: 'hidden',
              textOverflow: 'ellipsis',
              whiteSpace: 'nowrap'
            }}
          >
            {file.label}
          </span>
          <button
            aria-label={removeLabel.replace('{file}', file.label)}
            disabled={busy}
            onClick={() => onRemove(file.id)}
            style={{ ...QUICK_ENTRY_SMALL_BUTTON_STYLE, flexShrink: 0 }}
            type="button"
          >
            ×
          </button>
        </span>
      ))}
    </div>
  )
}

export function QuickEntryFileError({ message }: { message: null | string }) {
  return message ? (
    <div role="alert" style={{ color: 'var(--destructive, #ef4444)', fontSize: 11 }}>
      {message}
    </div>
  ) : null
}
