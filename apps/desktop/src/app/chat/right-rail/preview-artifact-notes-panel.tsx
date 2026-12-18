import { useStore } from '@nanostores/react'
import { type RefObject, useEffect, useId, useRef, useState } from 'react'

import { useI18n } from '@/i18n'
import { X } from '@/lib/icons'
import { notifyError } from '@/store/notifications'
import { $sessions, resolveComposerSessionKey } from '@/store/session'

import { stageComposerReview } from '../composer/focus'

import {
  $artifactNoteDrafts,
  $artifactNotes,
  activeArtifactNoteDraft,
  ARTIFACT_NOTE_MAX_CHARS,
  type ArtifactNoteDraft,
  artifactNoteLength,
  type ArtifactNotePick,
  artifactNotesEpoch,
  clearArtifactNotes,
  createArtifactNoteNonce,
  discardArtifactNoteDraft,
  formatArtifactNotesPrompt,
  MAX_NOTES,
  removeArtifactNote,
  resumeArtifactNoteDraft,
  saveArtifactNoteDraft,
  setArtifactNoteDraftText,
  validateArtifactNoteMessage
} from './preview-artifact-notes'

const BUTTON_CLASS =
  'rounded-md px-2 py-0.5 text-[0.6875rem] font-semibold text-muted-foreground transition-colors hover:bg-accent hover:text-foreground disabled:pointer-events-none disabled:opacity-40'

/**
 * Per-mount picker channel. A new nonce is minted for every (version, armed)
 * pair, so a frame left over from a previous version or mode never matches.
 * Accepted picks go straight to `onPick` with the hash they were validated
 * against; the editor state they open lives in the draft store, not here.
 */
export function useArtifactNoteChannel({
  armed,
  frameRef,
  hash,
  onPick
}: {
  armed: boolean
  frameRef: RefObject<HTMLIFrameElement | null>
  hash: string
  onPick: (pick: ArtifactNotePick, hash: string) => void
}) {
  // Render-phase reset keyed on (armed, hash): a memo whose callback ignores
  // `hash` would be cached across versions by the compiler.
  const key = armed ? `armed:${hash}` : ''
  const [mint, setMint] = useState({ key: '', nonce: '' })

  if (mint.key !== key) {
    setMint({ key, nonce: key ? createArtifactNoteNonce() : '' })
  }

  const nonce = mint.key === key ? mint.nonce : ''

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
        onPick(verdict.pick, hash)
      }
    }

    window.addEventListener('message', listener)

    return () => window.removeEventListener('message', listener)
  }, [armed, frameRef, hash, nonce, onPick])

  return { nonce }
}

const describePick = (pick: ArtifactNotePick) => `${pick.kind} ${pick.kind === 'text' ? `“${pick.quote}”` : pick.label}`

/** Editor for the open draft. Text is stored verbatim; the limit is shown, never enforced by clipping. */
function ArtifactNoteEditor({ artifactId, draft }: { artifactId: string; draft: ArtifactNoteDraft }) {
  const { t } = useI18n()
  const copy = t.artifactPreview
  const input = useRef<HTMLTextAreaElement>(null)
  const countId = useId()
  const length = artifactNoteLength(draft.text)
  const over = length > ARTIFACT_NOTE_MAX_CHARS
  const full = (useStore($artifactNotes)[artifactId]?.length ?? 0) >= MAX_NOTES
  const canSave = length > 0 && !over && !full

  useEffect(() => input.current?.focus(), [draft.key])

  const save = () => {
    if (canSave) {
      saveArtifactNoteDraft(artifactId, draft.key)
    }
  }

  return (
    <div className="flex flex-col gap-1" data-testid="artifact-note-draft">
      <span className="text-[0.6875rem] text-muted-foreground">
        v{draft.versionNumber} · {describePick(draft.pick)}
      </span>
      <textarea
        aria-describedby={countId}
        aria-invalid={over || undefined}
        aria-label={copy.notePlaceholder}
        className={
          'min-h-14 rounded-md border bg-background px-2 py-1 text-xs ' +
          (over ? 'border-destructive' : 'border-border')
        }
        onChange={event => setArtifactNoteDraftText(artifactId, draft.key, event.target.value)}
        onKeyDown={event => {
          if (event.key === 'Enter' && (event.metaKey || event.ctrlKey)) {
            event.preventDefault()
            save()
          }
        }}
        placeholder={copy.notePlaceholder}
        ref={input}
        value={draft.text}
      />
      {full && (
        <span className="text-xs text-muted-foreground" role="status">
          {MAX_NOTES}/{MAX_NOTES} · {copy.removeNote}
        </span>
      )}
      <div className="flex items-center justify-end gap-1">
        <span
          className={
            'mr-auto text-[0.625rem] tabular-nums ' +
            (over ? 'font-semibold text-destructive' : 'text-muted-foreground')
          }
          data-testid="artifact-note-count"
          id={countId}
        >
          {length}/{ARTIFACT_NOTE_MAX_CHARS}
        </span>
        <button className={BUTTON_CLASS} onClick={() => discardArtifactNoteDraft(artifactId, draft.key)} type="button">
          {t.common.cancel}
        </button>
        <button className={BUTTON_CLASS} disabled={!canSave} onClick={save} type="button">
          {copy.addNote}
        </button>
      </div>
    </div>
  )
}

/** Host-owned note editor + pending batch. Typing and sending stay in the host. */
export function ArtifactNotesPanel({
  artifactId,
  hash,
  sessionId,
  source,
  title
}: {
  artifactId: string
  hash: string
  /** The chat that produced the artifact: the only composer notes may land in. */
  sessionId: string
  source: string
  title: string
}) {
  const { t } = useI18n()
  const copy = t.artifactPreview
  const notes = useStore($artifactNotes)[artifactId] ?? []
  const allDrafts = useStore($artifactNoteDrafts)
  const draft = activeArtifactNoteDraft(allDrafts, artifactId, hash)
  // Other unsaved text on this version stays one click away instead of hidden.
  const parked = Object.values(allDrafts[artifactId]?.drafts ?? {}).filter(
    row => row.versionHash === hash && row.key !== draft?.key && row.text.trim()
  )
  const sending = useRef(false)
  const [busy, setBusy] = useState(false)

  // Staging is acknowledged and async: the batch goes only to the source chat's
  // composer, and only the notes that were sent leave the list once that
  // composer confirms the write. A failure (chat closed/switched, profile
  // changed, reply dropped) keeps every note. A wipe while the write was in
  // flight (gateway switch) makes the late ack a no-op. Nothing is ever submitted.
  const send = async () => {
    if (sending.current) {
      return
    }

    const batch = notes
    const epoch = artifactNotesEpoch()
    sending.current = true
    setBusy(true)

    try {
      const stillCurrent = () => epoch === artifactNotesEpoch()
      const draftKey = resolveComposerSessionKey(sessionId, $sessions.get()) ?? sessionId
      const staged = await stageComposerReview(
        [sessionId, draftKey], formatArtifactNotesPrompt(title, batch), stillCurrent, source
      )

      if (!stillCurrent()) {
        return
      }

      if (!staged) {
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

  if (!draft && notes.length === 0 && parked.length === 0) {
    return (
      <div className="border-t border-border/60 px-3 py-1.5 text-[0.6875rem] text-muted-foreground">
        {copy.notesHint}
      </div>
    )
  }

  return (
    <div className="flex max-h-[45%] flex-col gap-2 overflow-auto border-t border-border/60 px-3 py-2 text-xs">
      {draft && <ArtifactNoteEditor artifactId={artifactId} draft={draft} />}
      {parked.length > 0 && (
        <ul className="flex flex-col gap-1" data-testid="artifact-note-parked">
          {parked.map(row => (
            <li key={row.key}>
              <button
                className="w-full truncate rounded-md px-1 text-left text-[0.6875rem] text-muted-foreground italic hover:bg-accent hover:text-foreground"
                onClick={() => resumeArtifactNoteDraft(artifactId, row.key)}
                type="button"
              >
                v{row.versionNumber} · {describePick(row.pick)}: {row.text}
              </button>
            </li>
          ))}
        </ul>
      )}
      {notes.length > 0 && (
        <ol className="flex flex-col gap-1" data-testid="artifact-note-list">
          {notes.map((note, index) => (
            <li className="flex items-start gap-1" key={note.id}>
              <span className="shrink-0 font-semibold tabular-nums text-muted-foreground">
                {index + 1}. v{note.versionNumber}
                {note.versionHash !== hash ||
                notes.some(other => other.versionNumber === note.versionNumber && other.versionHash !== note.versionHash)
                  ? ` · ${note.versionHash.slice(0, 8)}`
                  : ''}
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
