import { useStore } from '@nanostores/react'
import { type RefObject, useEffect, useRef, useState } from 'react'

import { useI18n } from '@/i18n'
import { X } from '@/lib/icons'
import { notifyError } from '@/store/notifications'

import { stageComposerReview } from '../composer/focus'

import {
  $artifactNotes,
  addArtifactNote,
  type ArtifactNotePick,
  clearArtifactNotes,
  createArtifactNoteNonce,
  formatArtifactNotesPrompt,
  removeArtifactNote,
  validateArtifactNoteMessage
} from './preview-artifact-notes'

const BUTTON_CLASS =
  'rounded-md px-2 py-0.5 text-[0.6875rem] font-semibold text-muted-foreground transition-colors hover:bg-accent hover:text-foreground disabled:pointer-events-none disabled:opacity-40'

/**
 * Per-mount picker channel. A new nonce is minted for every (version, armed)
 * pair, so a frame left over from a previous version or mode never matches.
 */
export function useArtifactNoteChannel({
  armed,
  frameRef,
  hash
}: {
  armed: boolean
  frameRef: RefObject<HTMLIFrameElement | null>
  hash: string
}) {
  // Render-phase reset keyed on (armed, hash): a memo whose callback ignores
  // `hash` would be cached across versions by the compiler.
  const key = armed ? `armed:${hash}` : ''
  const [mint, setMint] = useState({ key: '', nonce: '' })

  if (mint.key !== key) {
    setMint({ key, nonce: key ? createArtifactNoteNonce() : '' })
  }

  const nonce = mint.key === key ? mint.nonce : ''
  const [pick, setPick] = useState<ArtifactNotePick | null>(null)

  useEffect(() => setPick(null), [nonce])

  useEffect(() => {
    if (!armed) {
      return
    }

    const listener = (event: MessageEvent<unknown>) => {
      const verdict = validateArtifactNoteMessage(event, {
        armed,
        hash,
        nonce,
        source: frameRef.current?.contentWindow ?? null
      })

      if (verdict.ok) {
        setPick(verdict.pick)
      }
    }

    window.addEventListener('message', listener)

    return () => window.removeEventListener('message', listener)
  }, [armed, frameRef, hash, nonce])

  return { clearPick: () => setPick(null), nonce, pick }
}

/** Host-owned note editor + pending batch. Typing and sending stay in the host. */
export function ArtifactNotesPanel({
  artifactId,
  clearPick,
  hash,
  pick,
  sessionId,
  title,
  versionNumber
}: {
  artifactId: string
  clearPick: () => void
  hash: string
  pick: ArtifactNotePick | null
  /** The chat that produced the artifact: the only composer notes may land in. */
  sessionId: string
  title: string
  versionNumber: number
}) {
  const { t } = useI18n()
  const copy = t.artifactPreview
  const notes = useStore($artifactNotes)[artifactId] ?? []
  const [draft, setDraft] = useState('')
  const input = useRef<HTMLTextAreaElement>(null)
  const sending = useRef(false)
  const [busy, setBusy] = useState(false)

  useEffect(() => {
    setDraft('')

    if (pick) {
      input.current?.focus()
    }
  }, [pick])

  const save = () => {
    if (!pick) {
      return
    }

    if (addArtifactNote({ ...pick, artifactId, note: draft, versionHash: hash, versionNumber })) {
      clearPick()
    }
  }

  // Staging is acknowledged and async: the batch goes only to the source chat's
  // composer, and only the notes that were sent leave the list once that
  // composer confirms the write. A failure (chat closed/switched, profile
  // changed, reply dropped) keeps every note. Nothing is ever submitted.
  const send = async () => {
    if (sending.current) {
      return
    }

    const batch = notes
    sending.current = true
    setBusy(true)

    try {
      if (!(await stageComposerReview([sessionId], formatArtifactNotesPrompt(title, batch)))) {
        notifyError(new Error(copy.notesNoComposer), copy.notesNoComposer)

        return
      }

      for (const note of batch) {
        removeArtifactNote(artifactId, note.id)
      }
    } finally {
      sending.current = false
      setBusy(false)
    }
  }

  if (!pick && notes.length === 0) {
    return (
      <div className="border-t border-border/60 px-3 py-1.5 text-[0.6875rem] text-muted-foreground">
        {copy.notesHint}
      </div>
    )
  }

  return (
    <div className="flex max-h-[45%] flex-col gap-2 overflow-auto border-t border-border/60 px-3 py-2 text-xs">
      {pick && (
        <div className="flex flex-col gap-1" data-testid="artifact-note-draft">
          <span className="text-[0.6875rem] text-muted-foreground">
            v{versionNumber} · {pick.kind} {pick.kind === 'text' ? `“${pick.quote}”` : pick.label}
          </span>
          <textarea
            aria-label={copy.notePlaceholder}
            className="min-h-14 rounded-md border border-border bg-background px-2 py-1 text-xs"
            onChange={event => setDraft(event.target.value)}
            onKeyDown={event => {
              if (event.key === 'Enter' && (event.metaKey || event.ctrlKey)) {
                event.preventDefault()
                save()
              }
            }}
            placeholder={copy.notePlaceholder}
            ref={input}
            value={draft}
          />
          <div className="flex justify-end gap-1">
            <button className={BUTTON_CLASS} onClick={clearPick} type="button">
              {t.common.cancel}
            </button>
            <button className={BUTTON_CLASS} disabled={!draft.trim()} onClick={save} type="button">
              {copy.addNote}
            </button>
          </div>
        </div>
      )}
      {notes.length > 0 && (
        <ol className="flex flex-col gap-1" data-testid="artifact-note-list">
          {notes.map((note, index) => (
            <li className="flex items-start gap-1" key={note.id}>
              <span className="shrink-0 font-semibold tabular-nums text-muted-foreground">
                {index + 1}. v{note.versionNumber}
              </span>
              <span className="min-w-0 flex-1 break-words">{note.note}</span>
              <button
                aria-label={copy.removeNote}
                className={BUTTON_CLASS}
                onClick={() => removeArtifactNote(artifactId, note.id)}
                type="button"
              >
                <X className="size-3" />
              </button>
            </li>
          ))}
        </ol>
      )}
      {notes.length > 0 && (
        <div className="flex justify-end gap-1">
          <button className={BUTTON_CLASS} onClick={() => clearArtifactNotes(artifactId)} type="button">
            {copy.clearNotes}
          </button>
          <button className={BUTTON_CLASS} disabled={busy} onClick={() => void send()} type="button">
            {copy.sendNotes(notes.length)}
          </button>
        </div>
      )}
    </div>
  )
}
