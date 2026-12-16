'use client'

import { type RefObject, useCallback, useEffect, useState } from 'react'

import { defaultBrushRadius, RemovalBrushControls, RemovalBrushSurface } from '@/components/removal-brush/removal-brush-editor'
import { useI18n } from '@/i18n'
import type { ImagePinEditAdapter, ImagePinEditCapability, ImagePinRoute } from '@/lib/image-pins/adapter'
import { type ImageBytesReader, readImageBytes, sha256Hex } from '@/lib/image-pins/source-hash'
import { exportRemovalMask } from '@/lib/removal-mask/capability'
import { readExifOrientation } from '@/lib/removal-mask/exif'
import { createMaskDocument, type MaskAction, type MaskDocument, maskReducer, type StrokeMode } from '@/lib/removal-mask/mask'
import { type ExifOrientation, type Size } from '@/lib/removal-mask/orientation'

import { ImagePinResult } from './image-pin-editor'

type Supported = Extract<ImagePinEditCapability, { kind: 'supported' }>

/** The exact bytes the brush is bound to: their hash, EXIF orientation and stored (pre-rotation) size. */
type BrushSource =
  | { kind: 'error' }
  | { kind: 'idle' }
  | { kind: 'reading' }
  | { kind: 'ready'; orientation: ExifOrientation; original: Size; sha256: string }
  | { kind: 'too-large'; maxPixels: number }

/** The browser lays out EXIF-rotated photos rotated, so orientations 5–8 swap the natural box back. */
function storedSize(img: HTMLImageElement | null, orientation: ExifOrientation): null | Size {
  const width = img?.naturalWidth ?? 0
  const height = img?.naturalHeight ?? 0

  if (!(width > 0 && height > 0)) {
    return null
  }

  return orientation >= 5 ? { height: width, width: height } : { height, width }
}

/**
 * Removal-brush state for the lightbox. The brush exists only while marking AND the
 * backend that owns the image declared `removal_mask` AND the adapter can submit a
 * mask; otherwise `available` is false and nothing is offered (no fallback edit).
 */
export function useImageRemovalBrush({
  adapter,
  capability,
  editing,
  imgRef,
  readBytes = readImageBytes,
  src
}: {
  adapter: ImagePinEditAdapter | null
  capability: ImagePinEditCapability | null
  editing: boolean
  imgRef: RefObject<HTMLImageElement | null>
  readBytes?: ImageBytesReader
  src: string
}) {
  const supported: null | Supported = capability?.kind === 'supported' ? capability : null
  const removalMask = supported?.removalMask ?? null
  const available = Boolean(editing && removalMask && adapter?.submitRemoval)
  const [tool, setTool] = useState<'brush' | 'pins'>('pins')
  const [source, setSource] = useState<BrushSource>({ kind: 'idle' })
  const [doc, setDoc] = useState<MaskDocument | null>(null)
  const [mode, setMode] = useState<StrokeMode>('add')
  const [readTick, setReadTick] = useState(0)
  const active = available && tool === 'brush'
  const maxPixels = removalMask?.maxPixels ?? null

  useEffect(() => {
    if (!available) {
      setTool('pins')
    }
  }, [available])

  // New bytes behind the viewer, or leaving brush mode, drops the strokes.
  useEffect(() => {
    setDoc(null)
    setSource({ kind: 'idle' })
  }, [src])

  useEffect(() => {
    if (!active) {
      return
    }

    let live = true
    setSource({ kind: 'reading' })
    readBytes(src).then(
      async bytes => {
        const orientation = readExifOrientation(new Uint8Array(bytes))
        const original = storedSize(imgRef.current, orientation)
        const sha256 = await sha256Hex(bytes)

        if (!live) {
          return
        }

        if (!original || bytes.byteLength === 0) {
          setSource({ kind: 'error' })
        } else if (maxPixels !== null && original.width * original.height > maxPixels) {
          setSource({ kind: 'too-large', maxPixels })
        } else {
          setSource({ kind: 'ready', orientation, original, sha256 })
          setDoc(current =>
            current &&
            current.orientation === orientation &&
            current.original.width === original.width &&
            current.original.height === original.height
              ? current
              : createMaskDocument(original, orientation)
          )
        }
      },
      () => live && setSource({ kind: 'error' })
    )

    return () => {
      live = false
    }
  }, [active, imgRef, maxPixels, readBytes, readTick, src])

  const dispatch = useCallback((action: MaskAction) => setDoc(current => current && maskReducer(current, action)), [])

  return {
    active,
    available,
    dispatch,
    doc: active && source.kind === 'ready' ? doc : null,
    /** Forget the strokes and read the bytes again (after `source_changed`). */
    reload: () => {
      setDoc(null)
      setReadTick(tick => tick + 1)
    },
    clear: () => setDoc(current => current && createMaskDocument(current.original, current.orientation)),
    mode,
    setMode,
    setTool,
    source,
    supported,
    tool
  }
}

export type ImageRemovalBrush = ReturnType<typeof useImageRemovalBrush>

/** Drawn inside the box carrying the image's zoom/pan transform. */
export function ImageRemovalBrushOverlay({ brush }: { brush: ImageRemovalBrush }) {
  if (!brush.doc) {
    return null
  }

  return (
    <RemovalBrushSurface
      dispatch={brush.dispatch}
      doc={brush.doc}
      mode={brush.mode}
      radius={defaultBrushRadius(brush.doc.original)}
    />
  )
}

/** Pins | Remove area, shown only when the backend explicitly supports a removal mask. */
export function ImageEditToolSwitch({ brush }: { brush: ImageRemovalBrush }) {
  const copy = useI18n().t.imagePins

  if (!brush.available) {
    return null
  }

  return (
    <div aria-label={copy.toolLabel} className="flex gap-1 self-start rounded-md border border-border/70 p-0.5" role="group">
      {(['pins', 'brush'] as const).map(tool => (
        <button
          aria-pressed={brush.tool === tool}
          className="rounded px-2 py-1 text-xs hover:bg-accent aria-pressed:bg-accent aria-pressed:text-foreground"
          key={tool}
          onClick={() => brush.setTool(tool)}
          type="button"
        >
          {tool === 'pins' ? copy.toolPins : copy.toolBrush}
        </button>
      ))}
    </div>
  )
}

type RemoveState =
  | { kind: 'confirm' }
  | { kind: 'failed'; message: string }
  | { kind: 'idle' }
  | { kind: 'sending' }
  | { image: string; kind: 'sent'; route?: ImagePinRoute }

function sourceMessage(copy: ReturnType<typeof useI18n>['t']['imagePins'], source: BrushSource): null | string {
  switch (source.kind) {
    case 'reading':
    case 'idle':
      return copy.hashing
    case 'error':
      return copy.brushReadFailed
    case 'too-large':
      return copy.brushTooLarge((source.maxPixels / 1_000_000).toLocaleString(undefined, { maximumFractionDigits: 1 }))
    default:
      return null
  }
}

/** Brush controls plus the single confirmed Remove; the original file is never touched. */
export function ImageRemovalPanel({
  adapter,
  brush,
  onRecheck,
  src
}: {
  adapter: ImagePinEditAdapter | null
  brush: ImageRemovalBrush
  onRecheck: () => void
  src: string
}) {
  const copy = useI18n().t.imagePins
  const [state, setState] = useState<RemoveState>({ kind: 'idle' })
  const { doc, source, supported } = brush
  const painted = Boolean(doc?.strokes.some(stroke => stroke.mode === 'add'))
  const status = sourceMessage(copy, source)

  useEffect(() => {
    setState({ kind: 'idle' })
  }, [src])

  const confirm = async () => {
    if (!doc || !supported?.removalMask || source.kind !== 'ready' || !adapter?.submitRemoval) {
      return
    }

    const mask = exportRemovalMask(doc, supported.removalMask.format)

    if (mask.coveredPixels === 0) {
      setState({ kind: 'failed', message: copy.brushEmpty })

      return
    }

    setState({ kind: 'sending' })

    try {
      const result = await adapter.submitRemoval({ confirmed: supported, mask, sourceSha256: source.sha256 })

      if (result.ok) {
        brush.clear()
        setState({ image: result.image, kind: 'sent', route: result.route })
      } else if (result.code === 'source_changed') {
        // The file on disk is not the image the mask was painted on: never re-apply it.
        brush.reload()
        setState({ kind: 'failed', message: copy.brushSourceChanged })
      } else if (result.code === 'stale_target') {
        onRecheck()
        setState({ kind: 'failed', message: copy.staleTarget })
      } else {
        setState({ kind: 'failed', message: result.error })
      }
    } catch (error) {
      setState({ kind: 'failed', message: error instanceof Error ? error.message : String(error) })
    }
  }

  return (
    <div className="flex flex-col gap-2" data-slot="image-removal-panel">
      <p aria-live="polite" className="text-xs text-muted-foreground" role="status">
        {status ?? copy.brushHint}
      </p>
      {doc && <RemovalBrushControls dispatch={brush.dispatch} doc={doc} mode={brush.mode} onModeChange={brush.setMode} />}
      <p className="text-xs text-muted-foreground">{copy.brushOriginalKept}</p>
      {state.kind === 'sent' && (
        <>
          <p role="status">{copy.brushSent}</p>
          <ImagePinResult copy={copy} image={state.image} route={state.route} />
        </>
      )}
      {state.kind === 'failed' && (
        <p className="text-destructive" role="alert">
          {copy.sendFailed(state.message)}
        </p>
      )}
      {state.kind === 'confirm' && supported && doc ? (
        <div aria-live="polite" className="flex items-center gap-2" role="group">
          <span className="flex-1 font-medium">{copy.brushConfirm(supported.provider, supported.model)}</span>
          <button className="rounded-md px-2 py-1 text-xs hover:bg-accent" onClick={() => setState({ kind: 'idle' })} type="button">
            {copy.cancel}
          </button>
          <button
            autoFocus
            className="rounded-md bg-primary px-2 py-1 text-xs text-primary-foreground"
            onClick={() => void confirm()}
            type="button"
          >
            {copy.brushRemove}
          </button>
        </div>
      ) : (
        <button
          className="self-end rounded-md bg-primary px-3 py-1.5 text-xs text-primary-foreground disabled:opacity-50"
          disabled={!doc || !painted || state.kind === 'sending'}
          onClick={() => setState({ kind: 'confirm' })}
          type="button"
        >
          {state.kind === 'sending' ? copy.sending : copy.brushRemove}
        </button>
      )}
    </div>
  )
}
