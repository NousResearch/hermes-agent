import { useStore } from '@nanostores/react'
import { type RefObject, useEffect, useRef, useState } from 'react'

import { requestComposerInsert } from '@/app/chat/composer/focus'
import type { CodeEditorApi } from '@/components/chat/code-editor'
import { useI18n } from '@/i18n'
import { isComposerChord } from '@/lib/keybinds/chords'
import { cn } from '@/lib/utils'
import { requestGatewayForActiveRoute } from '@/store/active-route-request'
import { activeGatewayProfileKey } from '@/store/gateway'
import { $currentCwd } from '@/store/session'

import {
  $sentSelections,
  lastSentSelection,
  recordStagedSelection,
  selectionComposerText,
  selectionStale
} from './editor-selection'

export type SelectionNoticeKind = null | 'denied' | 'sent' | 'staged' | 'stale'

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

  // Staged (in the composer) vs sent (submitted): the record flips when a prompt carrying it is sent.
  const delivery = useStore($sentSelections).findLast(item => item.path === filePath)?.delivery

  const send = () => {
    const range = editorApiRef.current?.getSelection()

    if (!range || !filePath) {
      return false
    }

    const unsaved = draftRef.current !== baselineRef.current
    const version = bufferVersionRef.current
    // The gateway's own @-reference deny rules decide; nothing is staged until it allows the file.
    void allowedToAttach(filePath).then(allowed => {
      if (!allowed) {
        setNotice('denied')

        return
      }

      const sent = { ...range, path: filePath, unsaved, version, workspace: $currentCwd.get() || '' }
      recordStagedSelection(sent)
      requestComposerInsert(selectionComposerText(sent), { mode: 'block', target: 'active' })
      setNotice('staged')
    })

    return true
  }

  const sendRef = useRef(send)
  sendRef.current = send

  useEffect(() => {
    if (!editing) {
      return
    }

    const onKeyDown = (event: KeyboardEvent) => {
      // Every tab in edit mode listens; only the editor holding focus sends (a hidden tab's
      // editor would otherwise stage its own, unrelated selection).
      if (isComposerChord(event) && editorApiRef.current?.hasFocus() && sendRef.current()) {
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
    setNotice(selectionStale(sent, draftRef.current) ? 'stale' : sent.delivery)
  }

  // Every buffer change bumps the version a later send records.
  const track = (onChange: (value: string) => void, value: string) => {
    bufferVersionRef.current += 1
    onChange(value)
  }

  const shown = notice === 'staged' && delivery === 'sent' ? 'sent' : notice

  return { editorApiRef, notice: shown, reveal, send, track }
}

export type EditorSelectionSend = ReturnType<typeof useEditorSelectionSend>

async function allowedToAttach(path: string): Promise<boolean> {
  try {
    const result = await requestGatewayForActiveRoute<{ allowed?: boolean }>(activeGatewayProfileKey(), 'complete.attach_check', {
      path
    })

    return result?.allowed === true
  } catch {
    // An older gateway without the check, or no gateway: refuse rather than stage unchecked text.
    return false
  }
}

export function SelectionNotice({ notice }: { notice: SelectionNoticeKind }) {
  const { t } = useI18n()

  if (!notice) {
    return null
  }

  const text =
    notice === 'denied'
      ? t.preview.selectionDenied
      : notice === 'stale'
        ? t.preview.selectionStale
        : notice === 'staged'
          ? t.preview.selectionStaged
          : t.preview.selectionSent

  return (
    <div
      className={cn(
        'shrink-0 border-b px-3 py-1.5 text-[0.7rem] leading-relaxed break-words',
        notice === 'sent' || notice === 'staged'
          ? 'border-border text-muted-foreground'
          : 'border-ds-warning/40 bg-ds-warning/10 font-semibold text-ds-warning'
      )}
      data-selection-notice={notice}
      role="status"
    >
      {text}
    </div>
  )
}
