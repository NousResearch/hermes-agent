import { type DragEvent, type RefObject, useCallback, useEffect, useState } from 'react'

import type { Translations } from '@/i18n'
import type { QuickComposerEvent, QuickComposerState, QuickEntryFileAttachment } from '@/store/quick-entry'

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
  inputRef: RefObject<HTMLInputElement | null>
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

      for (const file of files) {
        const filePath = api?.getPathForFile?.(file) ?? ''
        const staged = filePath ? await api?.quickEntry?.stageFile?.(filePath).catch(() => null) : null

        if (staged) {
          dispatch({ file: staged, type: 'file' })
        } else {
          setFileError(copy.fileUnavailable.replace('{file}', file.name || '?'))
        }
      }
      requestAnimationFrame(() => inputRef.current?.focus())
    },
    [copy, dispatch, inputRef]
  )

  const busy = !state.connected || state.submitting || state.unknownSubmitId !== null

  return {
    fileError,
    onDrop: (event: DragEvent) => {
      event.preventDefault()

      if (!busy) {
        void stageFiles(Array.from(event.dataTransfer.files))
      }
    },
    removeFile: (id: string) => {
      dispatch({ id, type: 'file-remove' })
      void window.hermesDesktop?.quickEntry?.releaseFile?.(id)
    }
  }
}

export function QuickEntryFileChips({
  busy,
  files,
  onRemove,
  removeLabel
}: {
  busy: boolean
  files: QuickEntryFileAttachment[]
  onRemove: (id: string) => void
  removeLabel: string
}) {
  return files.map(file => (
    <span
      data-slot="quick-entry-file"
      key={file.id}
      style={{ alignItems: 'center', display: 'flex', gap: 4, maxWidth: 180, minWidth: 0 }}
    >
      <span
        style={{
          color: 'var(--foreground, #eee)',
          fontSize: 11,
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
        style={QUICK_ENTRY_SMALL_BUTTON_STYLE}
        type="button"
      >
        ×
      </button>
    </span>
  ))
}

export function QuickEntryFileError({ message }: { message: null | string }) {
  return message ? (
    <div role="alert" style={{ color: 'var(--destructive, #ef4444)', fontSize: 11 }}>
      {message}
    </div>
  ) : null
}
