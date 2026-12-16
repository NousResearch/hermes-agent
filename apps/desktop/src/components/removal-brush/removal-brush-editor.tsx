// Removal brush drawn over the lightbox image: paint what the image backend should
// remove. Strokes are stored in the image's ORIGINAL pixel space (EXIF rotation
// undone), undo/redo replays the stroke list exactly, and the tint shows exactly
// what exports. Mounted by `components/chat/image-removal-brush.tsx` only when the
// backend that owns the image declared `removal_mask`.

import { type PointerEvent, useCallback, useId, useMemo } from 'react'

import { Button } from '@/components/ui/button'
import { useI18n } from '@/i18n'
import type { MaskAction, MaskDocument, Stroke, StrokeMode } from '@/lib/removal-mask/mask'
import { displaySize, type ExifOrientation, originalToDisplay, type Point, type Size } from '@/lib/removal-mask/orientation'

/** Brush radius in image pixels: ~1/80 of the longer side, never below 2 px. */
export function defaultBrushRadius(original: Size): number {
  return Math.max(2, Math.round(Math.max(original.width, original.height) / 80))
}

/**
 * The paint surface. It sits in the box that carries the image's own zoom/pan
 * transform, so `getBoundingClientRect()` maps client pixels to display pixels
 * at any zoom. Pointer events stop here: a stroke never pans the stage, closes
 * the viewer or places a pin.
 */
export function RemovalBrushSurface({
  dispatch,
  doc,
  mode,
  radius
}: {
  dispatch: (action: MaskAction) => void
  doc: MaskDocument
  mode: StrokeMode
  /** Brush radius in image pixels. */
  radius: number
}) {
  const shown = displaySize(doc.original, doc.orientation)
  const maskId = `removal-brush-${useId().replace(/:/g, '')}`

  const toDisplay = useCallback(
    (event: PointerEvent<SVGSVGElement>): Point => {
      const box = event.currentTarget.getBoundingClientRect()

      return {
        x: ((event.clientX - box.left) / (box.width || 1)) * shown.width,
        y: ((event.clientY - box.top) / (box.height || 1)) * shown.height
      }
    },
    [shown.height, shown.width]
  )

  const visible = useMemo(() => (doc.draft ? [...doc.strokes, doc.draft] : doc.strokes), [doc])

  return (
    <svg
      className="pointer-events-auto absolute inset-0 size-full touch-none"
      data-slot="removal-brush-surface"
      data-testid="removal-brush-surface"
      onClick={event => event.stopPropagation()}
      onPointerCancel={event => {
        event.stopPropagation()
        dispatch({ type: 'cancel' })
      }}
      onPointerDown={event => {
        event.stopPropagation()
        event.currentTarget.setPointerCapture?.(event.pointerId)
        dispatch({ mode, point: toDisplay(event), radius, type: 'begin' })
      }}
      onPointerMove={event => {
        event.stopPropagation()

        if (event.buttons & 1) {
          dispatch({ point: toDisplay(event), type: 'extend' })
        }
      }}
      onPointerUp={event => {
        event.stopPropagation()
        dispatch({ type: 'commit' })
      }}
      preserveAspectRatio="none"
      style={{ cursor: 'crosshair' }}
      viewBox={`0 0 ${shown.width} ${shown.height}`}
    >
      {/* Strokes paint a mask in order (erase = black), so the tint shows exactly what exports. */}
      <mask id={maskId} maskUnits="userSpaceOnUse">
        {visible.map((stroke, i) => (
          <StrokePath key={i} orientation={doc.orientation} original={doc.original} stroke={stroke} />
        ))}
      </mask>
      <rect fill="rgb(255 64 64 / 0.55)" height={shown.height} mask={`url(#${maskId})`} width={shown.width} />
    </svg>
  )
}

/** Paint / erase / undo / redo for one mask document. */
export function RemovalBrushControls({
  dispatch,
  doc,
  mode,
  onModeChange
}: {
  dispatch: (action: MaskAction) => void
  doc: MaskDocument
  mode: StrokeMode
  onModeChange: (mode: StrokeMode) => void
}) {
  const copy = useI18n().t.imagePins

  return (
    <div className="flex flex-wrap gap-1.5" data-slot="removal-brush-controls" role="toolbar">
      <Button aria-pressed={mode === 'add'} onClick={() => onModeChange('add')} size="xs" variant="outline">
        {copy.brushPaint}
      </Button>
      <Button aria-pressed={mode === 'erase'} onClick={() => onModeChange('erase')} size="xs" variant="outline">
        {copy.brushErase}
      </Button>
      <Button disabled={!doc.strokes.length} onClick={() => dispatch({ type: 'undo' })} size="xs" variant="outline">
        {copy.brushUndo}
      </Button>
      <Button disabled={!doc.redo.length} onClick={() => dispatch({ type: 'redo' })} size="xs" variant="outline">
        {copy.brushRedo}
      </Button>
    </div>
  )
}

function StrokePath({ orientation, original, stroke }: { orientation: ExifOrientation; original: Size; stroke: Stroke }) {
  const pts = stroke.points.map(p => originalToDisplay(p, original, orientation))
  const d = pts.map((p, i) => `${i ? 'L' : 'M'}${p.x} ${p.y}`).join(' ')

  return (
    <path
      d={pts.length === 1 ? `${d} l0.01 0` : d}
      data-mode={stroke.mode}
      fill="none"
      stroke={stroke.mode === 'add' ? 'white' : 'black'}
      strokeLinecap="round"
      strokeLinejoin="round"
      strokeWidth={stroke.radius * 2}
    />
  )
}
