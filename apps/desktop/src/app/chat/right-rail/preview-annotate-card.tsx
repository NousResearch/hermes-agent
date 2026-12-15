import { useEffect, useRef } from 'react'

import { useSurfaceDictation } from '@/app/chat/composer/hooks/use-surface-dictation'
import { Codicon } from '@/components/ui/codicon'
import { useI18n } from '@/i18n'
import {
  ANNOTATE_CARD_HEIGHT,
  ANNOTATE_CARD_WIDTH,
  ANNOTATE_MARKER_SIZE,
  ANNOTATE_PILL_BG,
  ANNOTATE_PILL_FG,
  ANNOTATE_PILL_SEND
} from '@/lib/preview-annotate'

const PAD = 12
const GAP = 8

interface AnnotateCardPlacement {
  left: number
  top: number
}

interface PlaceAnnotateCardInput {
  paneHeight: number
  paneWidth: number
  rect: { height: number; width: number; x: number; y: number }
}

interface PreviewAnnotateCardProps extends AnnotateCardPlacement {
  note: string
  number: number
  onCancel: () => void
  onChange: (note: string) => void
  onSave: () => void
  /** The preview tab's session owner: the mic warm-up and transcription go to its connection and
   *  profile, not whichever chat the window has in front. */
  owner: { connectionId: null | string; profile: null | string }
  placeholder: string
  saveLabel: string
  title: string
}

// One key per pin draft object: a new pin remounts the card, and with it the card's recorder.
const annotateDraftKeys = new WeakMap<object, number>()
let annotateDraftSerial = 0

export function annotateDraftKey(draft: object): number {
  let key = annotateDraftKeys.get(draft)

  if (key === undefined) {
    key = ++annotateDraftSerial
    annotateDraftKeys.set(draft, key)
  }

  return key
}

/** Scrolling replaces the geometry, not the pin or its in-flight dictation. */
export function repositionDraft<T extends { rect: object }>(draft: T, rect: T['rect']): T {
  const next = { ...draft, rect }
  annotateDraftKeys.set(next, annotateDraftKey(draft))

  return next
}

export function placeAnnotateCard({ paneHeight, paneWidth, rect }: PlaceAnnotateCardInput): AnnotateCardPlacement {
  const width = Math.min(ANNOTATE_CARD_WIDTH, Math.max(0, paneWidth - PAD * 2))
  const maxLeft = Math.max(PAD, paneWidth - width - PAD)
  const maxTop = Math.max(PAD, paneHeight - ANNOTATE_CARD_HEIGHT - PAD)
  const pinRight = rect.x + ANNOTATE_MARKER_SIZE / 2
  const preferRight = pinRight + GAP
  const preferLeft = rect.x - ANNOTATE_MARKER_SIZE / 2 - GAP - width

  const left =
    preferRight + width + PAD <= paneWidth || preferLeft < PAD
      ? Math.min(Math.max(PAD, preferRight), maxLeft)
      : Math.min(Math.max(PAD, preferLeft), maxLeft)

  const top = Math.min(Math.max(PAD, rect.y - ANNOTATE_CARD_HEIGHT / 2), maxTop)

  return { left, top }
}

export function PreviewAnnotateCard({
  left,
  note,
  number,
  onCancel,
  onChange,
  onSave,
  owner,
  placeholder,
  saveLabel,
  title,
  top
}: PreviewAnnotateCardProps) {
  const { t } = useI18n()
  const field = useRef<HTMLInputElement>(null)
  // The transcript settles after an await: append to the note as it is then, not as it was at mic-open.
  const noteRef = useRef(note)
  noteRef.current = note

  // Mount one card per pin draft (the pane keys it): closing the pin unmounts this recorder, which
  // drops a take still transcribing, so late words reach neither the next pin nor the chat composer.
  // Words only ever land in this pin's field; saving stays an explicit click or Enter.
  const dictation = useSurfaceDictation({
    focusInput: () => field.current?.focus(),
    onTranscript: text => {
      const words = text.trim()
      const current = noteRef.current

      if (words) {
        onChange(current && !/\s$/.test(current) ? `${current} ${words}` : current + words)
      }
    },
    owner
  })

  const listening = dictation.status !== 'idle'

  useEffect(() => {
    field.current?.focus()
  }, [number])

  return (
    <form
      aria-label={title}
      className="absolute z-20 flex h-11 w-[min(17.5rem,calc(100%-1.5rem))] items-center gap-1 rounded-full pl-4 pr-1 shadow-nous"
      data-annotate-card="true"
      data-annotate-number={number}
      onSubmit={event => {
        event.preventDefault()

        // A take still recording or transcribing has words the person has not reviewed yet.
        if (!listening) {
          onSave()
        }
      }}
      style={{
        background: ANNOTATE_PILL_BG,
        boxShadow: '0 10px 28px rgba(0, 0, 0, 0.32), 0 0 0 1px rgba(255, 255, 255, 0.08)',
        color: ANNOTATE_PILL_FG,
        left,
        top
      }}
    >
      <input
        aria-label={placeholder}
        autoComplete="off"
        className="min-w-0 flex-1 bg-transparent text-[0.8125rem] leading-5 placeholder:text-white/45"
        onChange={event => onChange(event.target.value)}
        onKeyDown={event => {
          if (event.key === 'Escape') {
            event.preventDefault()

            // Escape discards the take first; a second Escape closes the pin.
            if (dictation.status === 'recording') {
              dictation.cancel()
            } else {
              onCancel()
            }
          }
        }}
        placeholder={placeholder}
        ref={field}
        spellCheck
        style={{ caretColor: ANNOTATE_PILL_FG, color: ANNOTATE_PILL_FG, colorScheme: 'dark' }}
        value={note}
      />
      {dictation.status === 'recording' ? (
        <button
          aria-label={t.composer.cancelDictation}
          className="grid size-7 shrink-0 place-items-center rounded-full text-white/70 hover:text-white"
          data-annotate-dictation-cancel="true"
          onClick={dictation.cancel}
          type="button"
        >
          <Codicon name="close" size="0.875rem" />
        </button>
      ) : null}
      <button
        aria-label={
          dictation.status === 'recording'
            ? t.composer.stopDictation
            : dictation.status === 'transcribing'
              ? t.composer.transcribing
              : t.composer.dictate
        }
        aria-pressed={dictation.status === 'recording'}
        className="grid size-7 shrink-0 place-items-center rounded-full text-white/85 hover:text-white disabled:opacity-60"
        data-annotate-dictation={dictation.status}
        disabled={dictation.status === 'transcribing'}
        onClick={dictation.dictate}
        type="button"
      >
        <Codicon
          name={dictation.status === 'recording' ? 'debug-stop' : dictation.status === 'transcribing' ? 'loading' : 'mic'}
          size="0.875rem"
          spinning={dictation.status === 'transcribing'}
        />
      </button>
      <button
        aria-label={saveLabel}
        className="grid size-8 shrink-0 place-items-center rounded-full text-white/85 hover:text-white disabled:opacity-60"
        disabled={listening}
        style={{ background: ANNOTATE_PILL_SEND }}
        type="submit"
      >
        <Codicon name="arrow-up" size="0.875rem" />
      </button>
    </form>
  )
}
