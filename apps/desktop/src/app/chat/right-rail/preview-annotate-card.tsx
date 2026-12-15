import { type ReactNode, useEffect, useRef } from 'react'

import { Codicon } from '@/components/ui/codicon'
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
  /** Room left under the pill inside the pane; the Adjust panel scrolls past it. */
  panelMaxHeight?: number
  top: number
}

interface PlaceAnnotateCardInput {
  /** Place the card above or below the target instead of beside its marker, where it fits. */
  clearTarget?: boolean
  /** Total height the card needs, e.g. with the Adjust panel open. */
  height?: number
  paneHeight: number
  paneWidth: number
  rect: { height: number; width: number; x: number; y: number }
}

/** Optional "Adjust" control: only element picks offer it. */
interface AnnotateCardAdjust {
  label: string
  onToggle: () => void
  open: boolean
  panel: ReactNode
}

interface PreviewAnnotateCardProps extends AnnotateCardPlacement {
  adjust?: AnnotateCardAdjust
  note: string
  number: number
  onCancel: () => void
  onChange: (note: string) => void
  onSave: () => void
  placeholder: string
  saveLabel: string
  title: string
}

export function placeAnnotateCard({
  clearTarget = false,
  height = ANNOTATE_CARD_HEIGHT,
  paneHeight,
  paneWidth,
  rect
}: PlaceAnnotateCardInput): AnnotateCardPlacement {
  const placed = placeCard({
    clearTarget,
    height: Math.min(height, Math.max(ANNOTATE_CARD_HEIGHT, paneHeight - PAD * 2)),
    paneHeight,
    paneWidth,
    rect
  })

  return { ...placed, panelMaxHeight: Math.max(0, paneHeight - PAD - placed.top - ANNOTATE_CARD_HEIGHT - GAP) }
}

function placeCard({
  clearTarget = false,
  height = ANNOTATE_CARD_HEIGHT,
  paneHeight,
  paneWidth,
  rect
}: PlaceAnnotateCardInput): AnnotateCardPlacement {
  const width = Math.min(ANNOTATE_CARD_WIDTH, Math.max(0, paneWidth - PAD * 2))
  const maxLeft = Math.max(PAD, paneWidth - width - PAD)
  const maxTop = Math.max(PAD, paneHeight - height - PAD)

  // Adjusting: the user is watching the element change, so keep the card off it.
  if (clearTarget) {
    const below = rect.y + rect.height + GAP
    const above = rect.y - GAP - height
    const top = below + height + PAD <= paneHeight ? below : above >= PAD ? above : null

    if (top !== null) {
      return { left: Math.min(Math.max(PAD, rect.x), maxLeft), top }
    }
  }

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
  adjust,
  left,
  note,
  number,
  onCancel,
  onChange,
  onSave,
  panelMaxHeight,
  placeholder,
  saveLabel,
  title,
  top
}: PreviewAnnotateCardProps) {
  const field = useRef<HTMLInputElement>(null)

  useEffect(() => {
    field.current?.focus()
  }, [number])

  return (
    <div
      className="absolute z-20 w-[min(17.5rem,calc(100%-1.5rem))]"
      onKeyDown={event => {
        if (event.key === 'Escape') {
          // One gesture, one effect: the pane's own Escape would also navigate back.
          event.preventDefault()
          event.stopPropagation()
          onCancel()
        }
      }}
      style={{ left, top }}
    >
      <form
        aria-label={title}
        className="flex h-11 w-full items-center gap-1 rounded-full pl-4 pr-1 shadow-nous"
        data-annotate-card="true"
        data-annotate-number={number}
        onSubmit={event => {
          event.preventDefault()
          onSave()
        }}
        style={{
          background: ANNOTATE_PILL_BG,
          boxShadow: '0 10px 28px rgba(0, 0, 0, 0.32), 0 0 0 1px rgba(255, 255, 255, 0.08)',
          color: ANNOTATE_PILL_FG
        }}
      >
        <input
          aria-label={placeholder}
          autoComplete="off"
          className="min-w-0 flex-1 bg-transparent text-[0.8125rem] leading-5 placeholder:text-white/45"
          onChange={event => onChange(event.target.value)}
          placeholder={placeholder}
          ref={field}
          spellCheck
          style={{ caretColor: ANNOTATE_PILL_FG, color: ANNOTATE_PILL_FG, colorScheme: 'dark' }}
          value={note}
        />
        {adjust ? (
          <button
            aria-expanded={adjust.open}
            aria-label={adjust.label}
            className="grid size-8 shrink-0 place-items-center rounded-full text-white/70 hover:bg-white/10 hover:text-white aria-expanded:bg-white/15 aria-expanded:text-white"
            data-annotate-adjust-toggle="true"
            onClick={adjust.onToggle}
            type="button"
          >
            <Codicon name="text-size" size="0.875rem" />
          </button>
        ) : null}
        <button
          aria-label={saveLabel}
          className="grid size-8 shrink-0 place-items-center rounded-full text-white/85 hover:text-white"
          style={{ background: ANNOTATE_PILL_SEND }}
          type="submit"
        >
          <Codicon name="arrow-up" size="0.875rem" />
        </button>
      </form>
      {adjust?.open ? (
        <div className="overflow-y-auto overscroll-contain rounded-2xl" style={{ maxHeight: panelMaxHeight }}>
          {adjust.panel}
        </div>
      ) : null}
    </div>
  )
}
