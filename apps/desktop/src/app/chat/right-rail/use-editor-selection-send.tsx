import { type RefObject, useEffect, useRef, useState } from 'react'

import { requestComposerInsert } from '@/app/chat/composer/focus'
import type { CodeEditorApi } from '@/components/chat/code-editor'
import { useI18n } from '@/i18n'
import { isComposerChord } from '@/lib/keybinds/chords'
import { cn } from '@/lib/utils'
import { $currentCwd } from '@/store/session'

import { lastSentSelection, recordSentSelection, selectionComposerText, selectionDenied, selectionStale } from './editor-selection'

export type SelectionNoticeKind = null | 'denied' | 'sent' | 'stale'

interface Options {
  baselineRef: RefObject<string>
  draftRef: RefObject<string>
  editing: boolean
  filePath: null | string | undefined
}

/** Explicit selection send for the file editor: Send (button / Cmd+L) inserts the selected
 *  buffer text with its provenance; Reveal re-selects the sent range and reports staleness. */
export function useEditorSelectionSend({ baselineRef, draftRef, editing, filePath }: Options) {
  const [notice, setNotice] = useState<SelectionNoticeKind>(null)
  // The editor's live API and an edit counter (the buffer version).
  const editorApiRef = useRef<CodeEditorApi | null>(null)
  const bufferVersionRef = useRef(0)

  const send = () => {
    const range = editorApiRef.current?.getSelection()

    if (!range || !filePath) {
      return false
    }

    if (selectionDenied(filePath)) {
      setNotice('denied')

      return true
    }

    const sent = {
      ...range,
      path: filePath,
      unsaved: draftRef.current !== baselineRef.current,
      version: bufferVersionRef.current,
      workspace: $currentCwd.get() || ''
    }

    recordSentSelection(sent)
    requestComposerInsert(selectionComposerText(sent), { mode: 'block', target: 'active' })
    setNotice('sent')

    return true
  }

  const sendRef = useRef(send)
  sendRef.current = send

  useEffect(() => {
    if (!editing) {
      return
    }

    const onKeyDown = (event: KeyboardEvent) => {
      if (isComposerChord(event) && sendRef.current()) {
        event.preventDefault()
        event.stopPropagation()
      }
    }

    window.addEventListener('keydown', onKeyDown, { capture: true })

    return () => window.removeEventListener('keydown', onKeyDown, { capture: true })
  }, [editing])

  const reveal = () => {
    const sent = filePath ? lastSentSelection(filePath) : undefined

    if (!sent) {
      return
    }

    editorApiRef.current?.selectRange(sent.fromOffset, sent.toOffset)
    setNotice(selectionStale(sent, draftRef.current) ? 'stale' : 'sent')
  }

  // Every buffer change bumps the version a later send records.
  const track = (onChange: (value: string) => void, value: string) => {
    bufferVersionRef.current += 1
    onChange(value)
  }

  return { editorApiRef, notice, reveal, send, track }
}

export type EditorSelectionSend = ReturnType<typeof useEditorSelectionSend>

export function SelectionNotice({ notice }: { notice: SelectionNoticeKind }) {
  const { t } = useI18n()

  if (!notice) {
    return null
  }

  const text =
    notice === 'denied' ? t.preview.selectionDenied : notice === 'stale' ? t.preview.selectionStale : t.preview.selectionSent

  return (
    <span
      className={cn(
        'max-w-64 truncate rounded-md px-1.5 text-[0.625rem]',
        notice === 'sent' ? 'text-muted-foreground' : 'bg-ds-warning/10 font-semibold text-ds-warning'
      )}
      data-selection-notice={notice}
      role="status"
    >
      {text}
    </span>
  )
}
