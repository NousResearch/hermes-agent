'use client'

import { useStore } from '@nanostores/react'
import { type RefObject, useCallback, useEffect, useState } from 'react'

import {
  defaultBrushRadius,
  RemovalBrushControls,
  RemovalBrushSurface
} from '@/components/removal-brush/removal-brush-editor'
import { useI18n } from '@/i18n'
import type { ImagePinEditAdapter, ImagePinEditCapability } from '@/lib/image-pins/adapter'
import { type ImageBytesReader, readImageBytes, sha256Hex } from '@/lib/image-pins/source-hash'
import { exportRemovalMask } from '@/lib/removal-mask/capability'
import { readExifOrientation } from '@/lib/removal-mask/exif'
import { createMaskDocument, type MaskAction, maskReducer, type StrokeMode } from '@/lib/removal-mask/mask'
import { type ExifOrientation, type Size } from '@/lib/removal-mask/orientation'
import {
  $imagePinDrafts,
  EMPTY_IMAGE_REMOVAL_DRAFT,
  imagePinDraft,
  type ImagePinSendState,
  settleImageRemoval,
  updateImageRemovalDraft
} from '@/store/image-pins'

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
  draftKey,
  editing,
  imgRef,
  readBytes = readImageBytes,
  src
}: {
  adapter: ImagePinEditAdapter | null
  capability: ImagePinEditCapability | null
  /** The owner/session/source draft the strokes and the pending removal live on. */
  draftKey: null | string
  editing: boolean
  imgRef: RefObject<HTMLImageElement | null>
  readBytes?: ImageBytesReader
  src: string
}) {
  const supported: null | Supported = capability?.kind === 'supported' ? capability : null
  const removalMask = supported?.removalMask ?? null
  const available = Boolean(editing && draftKey && removalMask && adapter?.submitRemoval)
  const drafts = useStore($imagePinDrafts)
  const removal = (draftKey && drafts[draftKey]?.removal) || EMPTY_IMAGE_REMOVAL_DRAFT
  const [tool, setTool] = useState<'brush' | 'pins'>('pins')
  const [source, setSource] = useState<BrushSource>({ kind: 'idle' })
  const [mode, setMode] = useState<StrokeMode>('add')
  const [readTick, setReadTick] = useState(0)
  const active = available && tool === 'brush'
  const maxPixels = removalMask?.maxPixels ?? null
  // Strokes are shown only for the exact bytes they were painted on.
  const doc = active && source.kind === 'ready' && removal.sha256 === source.sha256 ? removal.doc : null

  useEffect(() => {
    if (!available) {
      setTool('pins')
    }
  }, [available])

  useEffect(() => {
    setSource({ kind: 'idle' })
  }, [draftKey, src])

  useEffect(() => {
    if (!active || !draftKey) {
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
          // Kept strokes survive only for the same digest; equal dimensions are not equal pixels.
          updateImageRemovalDraft(draftKey, current =>
            current.doc && current.sha256 === sha256
              ? current
              : { ...current, doc: createMaskDocument(original, orientation), sha256 }
          )
          setSource({ kind: 'ready', orientation, original, sha256 })
        }
      },
      () => live && setSource({ kind: 'error' })
    )

    return () => {
      live = false
    }
  }, [active, draftKey, imgRef, maxPixels, readBytes, readTick, src])

  const dispatch = useCallback(
    (action: MaskAction) =>
      draftKey &&
      updateImageRemovalDraft(draftKey, current =>
        current.doc ? { ...current, doc: maskReducer(current.doc, action) } : current
      ),
    [draftKey]
  )

  return {
    active,
    available,
    dispatch,
    doc,
    draftKey,
    /** Read the bytes again (after `source_changed`); strokes for another digest are dropped then. */
    reload: () => setReadTick(tick => tick + 1),
    mode,
    send: removal.send,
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
    <div
      aria-label={copy.toolLabel}
      className="flex gap-1 self-start rounded-md border border-border/70 p-0.5"
      role="group"
    >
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
  onRecheck
}: {
  adapter: ImagePinEditAdapter | null
  brush: ImageRemovalBrush
  onRecheck: () => void
}) {
  const copy = useI18n().t.imagePins
  const { doc, draftKey, send: state, source, supported } = brush
  const setState = (next: ImagePinSendState) =>
    draftKey && updateImageRemovalDraft(draftKey, r => ({ ...r, send: next }))
  const painted = Boolean(doc?.strokes.some(stroke => stroke.mode === 'add'))
  const status = sourceMessage(copy, source)

  const confirm = async () => {
    // Send state and result live on the owner's draft, so a remounted panel (tool
    // switch, close/reopen) still sees the request in flight and never sends it twice.
    const key = draftKey

    if (
      !key ||
      !doc ||
      !supported?.removalMask ||
      source.kind !== 'ready' ||
      !adapter?.submitRemoval ||
      imagePinDraft(key).removal?.send.kind === 'sending'
    ) {
      return
    }

    const settle = (next: ImagePinSendState) => updateImageRemovalDraft(key, r => ({ ...r, send: next }))
    const mask = exportRemovalMask(doc, supported.removalMask.format)

    if (mask.coveredPixels === 0) {
      settle({ kind: 'failed', message: copy.brushEmpty })

      return
    }

    // The revision being submitted: success settles exactly these strokes.
    const submitted = { sha256: source.sha256, strokes: doc.strokes }
    settle({ kind: 'sending' })

    try {
      const result = await adapter.submitRemoval({ confirmed: supported, mask, sourceSha256: source.sha256 })

      if (result.ok) {
        settleImageRemoval(key, submitted, { image: result.image, kind: 'sent', route: result.route })
      } else if (result.code === 'source_changed') {
        // The file on disk is not the image the mask was painted on: never re-apply it.
        updateImageRemovalDraft(key, r => (r.sha256 === submitted.sha256 ? { ...r, doc: null, sha256: null } : r))
        brush.draftKey === key && brush.reload()
        settle({ kind: 'failed', message: copy.brushSourceChanged })
      } else if (result.code === 'stale_target') {
        onRecheck()
        settle({ kind: 'failed', message: copy.staleTarget })
      } else {
        settle({ kind: 'failed', message: result.error })
      }
    } catch (error) {
      settle({ kind: 'failed', message: error instanceof Error ? error.message : String(error) })
    }
  }

  return (
    <div className="flex flex-col gap-2" data-slot="image-removal-panel">
      <p aria-live="polite" className="text-xs text-muted-foreground" role="status">
        {status ?? copy.brushHint}
      </p>
      {doc && (
        <RemovalBrushControls dispatch={brush.dispatch} doc={doc} mode={brush.mode} onModeChange={brush.setMode} />
      )}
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
          <button
            className="rounded-md px-2 py-1 text-xs hover:bg-accent"
            onClick={() => setState({ kind: 'idle' })}
            type="button"
          >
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
