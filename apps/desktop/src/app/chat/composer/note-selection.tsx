import { useCallback, useEffect, useRef, useState } from 'react'

import { Button } from '@/components/ui/button'
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle
} from '@/components/ui/dialog'
import { useI18n } from '@/i18n'
import {
  type ForegroundNoteExcerpt,
  type ForegroundNoteFailure,
  noteAttachmentFromExcerpt
} from '@/lib/foreground-note'
import type { ComposerAttachment } from '@/store/composer'
import { notify } from '@/store/notifications'

const FAILURE_KEYS = {
  ambiguous: 'ambiguous',
  changed: 'changed',
  locked: 'locked',
  'no-selection': 'noSelection',
  'not-notes': 'notNotes',
  unavailable: 'unavailable',
  unsupported: 'unsupported'
} as const satisfies Record<ForegroundNoteFailure, string>

/**
 * "Selection from Notes": one read per click, previewed before it is attached.
 * The excerpt is frozen when read; Attach adds exactly what the dialog shows.
 */
export function useNoteSelection(onAddAttachment?: (attachment: ComposerAttachment) => void) {
  const { t } = useI18n()
  const copy = t.composer.noteSelection
  const [supported, setSupported] = useState(false)
  const [pending, setPending] = useState<ForegroundNoteExcerpt | null>(null)
  const busy = useRef(false)

  useEffect(() => {
    const api = window.hermesDesktop?.foregroundNote
    let live = true

    if (!api || !onAddAttachment) {
      setSupported(false)

      return
    }

    void api
      .supported()
      .then(value => live && setSupported(Boolean(value)))
      .catch(() => live && setSupported(false))

    return () => {
      live = false
    }
  }, [onAddAttachment])

  const read = useCallback(async () => {
    const api = window.hermesDesktop?.foregroundNote

    if (!api || busy.current) {
      return
    }

    busy.current = true

    try {
      const result = await api.read()

      if (result.ok) {
        setPending(result.excerpt)
      } else {
        notify({ kind: 'error', title: copy.errorTitle, message: copy[FAILURE_KEYS[result.reason]] })
      }
    } catch {
      notify({ kind: 'error', title: copy.errorTitle, message: copy.unavailable })
    } finally {
      busy.current = false
    }
  }, [copy])

  const dialog = (
    <NoteSelectionDialog
      excerpt={pending}
      onAttach={excerpt => {
        onAddAttachment?.(noteAttachmentFromExcerpt(excerpt))
        setPending(null)
      }}
      onCancel={() => setPending(null)}
    />
  )

  return { dialog, read: supported ? read : undefined }
}

function NoteSelectionDialog({ excerpt, onAttach, onCancel }: NoteSelectionDialogProps) {
  const { t } = useI18n()
  const copy = t.composer.noteSelection

  return (
    <Dialog onOpenChange={open => !open && onCancel()} open={excerpt !== null}>
      <DialogContent className="max-w-lg" data-slot="note-selection-dialog">
        <DialogHeader>
          <DialogTitle>{copy.dialogTitle}</DialogTitle>
          <DialogDescription>{copy.dialogDescription}</DialogDescription>
        </DialogHeader>
        {excerpt && (
          <div className="grid gap-2">
            <div className="text-xs font-medium text-(--ui-text-secondary)" data-slot="note-selection-source">
              {excerpt.source}
            </div>
            <div
              className="max-h-72 overflow-auto whitespace-pre-wrap rounded-md border border-(--ui-stroke-tertiary) bg-(--ui-bg-secondary) p-3 text-sm leading-relaxed"
              data-slot="note-selection-preview"
            >
              {excerpt.truncated && excerpt.before ? '\u2026' : ''}
              <span className="text-(--ui-text-tertiary)">{excerpt.before}</span>
              <mark className="rounded-sm bg-(--ui-accent-subtle,rgba(255,214,10,0.35)) text-foreground">
                {excerpt.selection}
              </mark>
              <span className="text-(--ui-text-tertiary)">{excerpt.after}</span>
              {excerpt.truncated && excerpt.after ? '\u2026' : ''}
            </div>
            {excerpt.truncated && <div className="text-xs text-(--ui-text-tertiary)">{copy.truncated}</div>}
          </div>
        )}
        <DialogFooter>
          <Button onClick={onCancel} type="button" variant="ghost">
            {copy.cancel}
          </Button>
          <Button onClick={() => excerpt && onAttach(excerpt)} type="button">
            {copy.attach}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  )
}

interface NoteSelectionDialogProps {
  excerpt: ForegroundNoteExcerpt | null
  onAttach: (excerpt: ForegroundNoteExcerpt) => void
  onCancel: () => void
}
