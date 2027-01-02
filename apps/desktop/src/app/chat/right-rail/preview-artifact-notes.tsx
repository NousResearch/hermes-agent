import { useStore } from '@nanostores/react'
import { type PointerEvent as ReactPointerEvent, useRef, useState } from 'react'

import { requestComposerFocus, requestComposerInsert } from '@/app/chat/composer/focus'
import { useI18n } from '@/i18n'
import {
  type ArtifactNoteArea,
  artifactNotesForVersion,
  artifactNotesPrompt,
  emptyArtifactNoteStack,
  normaliseArtifactArea
} from '@/lib/preview-annotate/artifact-notes'
import { ANNOTATE_BLUE, ANNOTATE_BLUE_FILL, ANNOTATE_MARKER_SIZE } from '@/lib/preview-annotate/tokens'
import { $artifactNotes, clearSentArtifactNotes, deleteArtifactNote, saveArtifactNote } from '@/store/artifact-notes'

import { placeAnnotateCard, PreviewAnnotateCard } from './preview-annotate-card'

interface ArtifactNotesLayerProps {
  artifactId: string
  commenting: boolean
  title: string
  versionHash: string
  versionNumber: number
}

const toStyle = (area: ArtifactNoteArea) => ({
  height: `${area.height * 100}%`,
  left: `${area.x * 100}%`,
  top: `${area.y * 100}%`,
  width: `${area.width * 100}%`
})

/**
 * Host-side comment layer drawn ABOVE the sandboxed page.
 *
 * The page keeps its opaque origin and is never asked anything: the area comes
 * from pointer events on this layer, the note from a host field, and the only
 * way out is the user pressing "Add to chat" (fills the composer; never sends).
 * There is deliberately no `message` listener anywhere on this path.
 */
export function ArtifactNotesLayer({
  artifactId,
  commenting,
  title,
  versionHash,
  versionNumber
}: ArtifactNotesLayerProps) {
  const { t } = useI18n()
  const copy = t.artifactPreview
  const stack = useStore($artifactNotes)[artifactId] ?? emptyArtifactNoteStack()
  const layerRef = useRef<HTMLDivElement>(null)
  const [drag, setDrag] = useState<{ from: [number, number]; to: [number, number] } | null>(null)
  const [draft, setDraft] = useState<ArtifactNoteArea | null>(null)
  const [note, setNote] = useState('')
  const visible = artifactNotesForVersion(stack, versionHash)

  const fraction = (event: ReactPointerEvent): [number, number] => {
    const rect = layerRef.current!.getBoundingClientRect()

    return [
      rect.width ? (event.clientX - rect.left) / rect.width : 0,
      rect.height ? (event.clientY - rect.top) / rect.height : 0
    ]
  }

  const onPointerDown = (event: ReactPointerEvent<HTMLDivElement>) => {
    if (event.button !== 0 || draft) {
      return
    }

    const point = fraction(event)
    event.currentTarget.setPointerCapture?.(event.pointerId)
    setDrag({ from: point, to: point })
  }

  const onPointerMove = (event: ReactPointerEvent<HTMLDivElement>) => {
    if (drag) {
      setDrag({ ...drag, to: fraction(event) })
    }
  }

  const onPointerUp = (event: ReactPointerEvent<HTMLDivElement>) => {
    if (!drag) {
      return
    }

    const to = fraction(event)
    const [x1, y1] = drag.from
    const [x2, y2] = to
    setDrag(null)
    setDraft(
      normaliseArtifactArea({
        height: Math.abs(y2 - y1),
        width: Math.abs(x2 - x1),
        x: Math.min(x1, x2),
        y: Math.min(y1, y2)
      })
    )
    setNote('')
  }

  const cancelDraft = () => {
    setDraft(null)
    setNote('')
  }

  const saveDraft = () => {
    if (!draft) {
      return
    }

    saveArtifactNote(artifactId, { area: draft, note, versionHash, versionNumber })
    cancelDraft()
  }

  const addToChat = () => {
    const prompt = artifactNotesPrompt({
      currentVersionHash: versionHash,
      currentVersionNumber: versionNumber,
      notes: stack.notes,
      title
    })

    if (!prompt) {
      return
    }

    requestComposerInsert(prompt, { mode: 'block' })
    requestComposerFocus()
    clearSentArtifactNotes(artifactId)
  }

  const live = drag
    ? normaliseArtifactArea({
        height: Math.abs(drag.to[1] - drag.from[1]),
        width: Math.abs(drag.to[0] - drag.from[0]),
        x: Math.min(drag.from[0], drag.to[0]),
        y: Math.min(drag.from[1], drag.to[1])
      })
    : draft

  const layerRect = layerRef.current?.getBoundingClientRect()

  const cardPlacement =
    draft && layerRect
      ? placeAnnotateCard({
          paneHeight: layerRect.height,
          paneWidth: layerRect.width,
          rect: {
            height: draft.height * layerRect.height,
            width: draft.width * layerRect.width,
            x: (draft.x + draft.width) * layerRect.width,
            y: (draft.y + draft.height / 2) * layerRect.height
          }
        })
      : null

  return (
    <>
      <div
        aria-hidden={!commenting}
        className={commenting ? 'absolute inset-0 z-10 cursor-crosshair' : 'pointer-events-none absolute inset-0 z-10'}
        data-artifact-notes-overlay={commenting ? 'active' : 'idle'}
        onPointerDown={commenting ? onPointerDown : undefined}
        onPointerMove={commenting ? onPointerMove : undefined}
        onPointerUp={commenting ? onPointerUp : undefined}
        ref={layerRef}
      >
        {visible.map(item => (
          <div
            className="pointer-events-none absolute rounded-sm"
            data-artifact-note-marker={item.number}
            key={item.id}
            style={{ ...toStyle(item.area), background: ANNOTATE_BLUE_FILL, outline: `2px solid ${ANNOTATE_BLUE}` }}
          >
            <span
              className="absolute -left-2.5 -top-2.5 grid place-items-center rounded-full text-[0.625rem] font-bold text-white"
              style={{ background: ANNOTATE_BLUE, height: ANNOTATE_MARKER_SIZE, width: ANNOTATE_MARKER_SIZE }}
            >
              {item.number}
            </span>
          </div>
        ))}
        {live && (
          <div
            className="pointer-events-none absolute rounded-sm"
            style={{ ...toStyle(live), background: ANNOTATE_BLUE_FILL, outline: `2px dashed ${ANNOTATE_BLUE}` }}
          />
        )}
        {commenting && !stack.notes.length && !draft && !drag && (
          <div className="pointer-events-none absolute left-1/2 top-3 -translate-x-1/2 rounded-full bg-black/75 px-3 py-1 text-[0.6875rem] font-medium text-white">
            {copy.commentHint}
          </div>
        )}
      </div>
      {draft && (
        <div
          className="absolute inset-0 z-20"
          onPointerDown={event => event.target === event.currentTarget && cancelDraft()}
        >
          <PreviewAnnotateCard
            left={cardPlacement?.left ?? 12}
            note={note}
            number={stack.nextNumber}
            onCancel={cancelDraft}
            onChange={setNote}
            onSave={saveDraft}
            placeholder={copy.commentPlaceholder}
            saveLabel={copy.commentSave}
            title={copy.commentLabel(stack.nextNumber)}
            top={cardPlacement?.top ?? 12}
          />
        </div>
      )}
      {stack.notes.length > 0 && (
        <div className="absolute inset-x-3 bottom-3 z-20 grid gap-2 rounded-xl border border-border bg-popover/95 px-3 py-2 text-[0.6875rem] shadow-nous backdrop-blur">
          <ol className="grid min-w-0 gap-1">
            {stack.notes.map(item => (
              <li className="flex min-w-0 items-center gap-1.5" data-artifact-note-row={item.number} key={item.id}>
                <span className="shrink-0 font-bold tabular-nums" style={{ color: ANNOTATE_BLUE }}>
                  {item.number}
                </span>
                <span className="shrink-0 whitespace-nowrap text-muted-foreground">
                  {copy.commentOnVersion(item.versionNumber)}
                </span>
                <span className="min-w-0 flex-1 truncate">{item.note}</span>
                <button
                  aria-label={copy.removeComment(item.number)}
                  className="shrink-0 rounded px-1 text-muted-foreground hover:bg-accent hover:text-foreground"
                  onClick={() => deleteArtifactNote(artifactId, item.id)}
                  type="button"
                >
                  ×
                </button>
              </li>
            ))}
          </ol>
          <div className="flex items-center justify-end gap-2">
            <button
              className="rounded-md px-2 py-1 font-semibold text-muted-foreground hover:bg-accent hover:text-foreground"
              onClick={() => clearSentArtifactNotes(artifactId)}
              type="button"
            >
              {copy.discardComments}
            </button>
            <button
              className="rounded-md bg-primary px-2.5 py-1 font-semibold text-primary-foreground hover:bg-primary/90"
              onClick={addToChat}
              type="button"
            >
              {copy.addCommentsToChat(stack.notes.length)}
            </button>
          </div>
        </div>
      )}
    </>
  )
}
