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
import { imagePinResultSrc } from '@/lib/image-pins/api-adapter'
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

/** Re-read the confirmed source file on the gateway/profile the edit is confirmed against. */
function readOwnerImageSource(confirmed: Supported): Promise<string> {
  return confirmed.sourcePath && confirmed.route
    ? imagePinResultSrc(confirmed.sourcePath, confirmed.route)
    : Promise.reject(new Error('no confirmed owner file'))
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
  ownerIsCurrent,
  readBytes = readImageBytes,
  readOwnerSource = readOwnerImageSource,
  src
}: {
  adapter: ImagePinEditAdapter | null
  capability: ImagePinEditCapability | null
  /** The owner/session/source draft the strokes and the pending removal live on. */
  draftKey: null | string
  editing: boolean
  imgRef: RefObject<HTMLImageElement | null>
  /** Re-reads the owner: true only while `draftKey` still names it (checked around every owner read and submit). */
  ownerIsCurrent: (draftKey: string) => Promise<boolean>
  readBytes?: ImageBytesReader
  /** Fresh display source for the confirmed file, read on the confirmed owner's gateway. */
  readOwnerSource?: (confirmed: Supported) => Promise<string>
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
  // The source the lightbox `<img>` last finished loading (or failing): bytes can arrive
  // before the browser decoded the element, and its stored size is only known once it has.
  const [loaded, setLoaded] = useState<null | string>(null)
  const active = available && tool === 'brush'
  const maxPixels = removalMask?.maxPixels ?? null
  const refused = removal.refused ?? null
  const shown = (editing && draftKey && removal.shown) || null
  // What the lightbox displays and the brush hashes: the owner re-read once one exists.
  const displaySrc = shown?.src ?? src
  // Strokes are shown only for the exact bytes they were painted on.
  const doc =
    active && !refused && source.kind === 'ready' && removal.sha256 === source.sha256 ? removal.doc : null

  useEffect(() => {
    if (!available) {
      setTool('pins')
    }
  }, [available])

  useEffect(() => {
    setSource({ kind: 'idle' })
  }, [draftKey, displaySrc])

  // After `source_changed` the displayed bytes are stale (a cached data URL survives a
  // remount): re-read the owner's file before any repaint. Store-driven, so a lightbox
  // closed and reopened while the refusal was in flight refreshes too.
  useEffect(() => {
    if (!active || !draftKey || !refused || !supported) {
      return
    }

    let live = true
    setSource({ kind: 'reading' })
    const owned = async () => {
      if (!(await ownerIsCurrent(draftKey))) {
        throw new Error('the image owner changed')
      }
    }

    // The re-read is bound to this draft's owner before the read and again before it lands.
    owned()
      .then(() => readOwnerSource(supported))
      .then(async fresh => ({ fresh, sha256: await sha256Hex(await readBytes(fresh)) }))
      .then(async read => (await owned(), read))
      .then(
        ({ fresh, sha256 }) => {
          if (!live) {
            return
          }

          if (sha256 === refused) {
            // The owner's file still reads as the refused bytes: nothing to repaint on.
            setSource({ kind: 'error' })

            return
          }

          updateImageRemovalDraft(draftKey, current =>
            current.refused === refused
              ? { ...current, doc: null, refused: null, sha256: null, shown: { sha256, src: fresh } }
              : current
          )
        },
        () => live && setSource({ kind: 'error' })
      )

    return () => {
      live = false
    }
  }, [active, draftKey, ownerIsCurrent, readBytes, readOwnerSource, refused, supported])

  useEffect(() => {
    if (!active || !draftKey || refused) {
      return
    }

    let live = true
    setSource({ kind: 'reading' })
    readBytes(displaySrc).then(
      async bytes => {
        const orientation = readExifOrientation(new Uint8Array(bytes))
        const img = imgRef.current
        const original = storedSize(img, orientation)
        const sha256 = await sha256Hex(bytes)

        if (!live) {
          return
        }

        if (!original && loaded !== displaySrc) {
          // Not decoded yet: the element's load (or error) re-runs this read.
          return
        }

        // Strokes go only on the bytes the lightbox shows and the owner re-read verified.
        const mismatch = (shown && shown.sha256 !== sha256) || (img && img.getAttribute('src') !== displaySrc)

        if (!original || bytes.byteLength === 0 || mismatch) {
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
  }, [active, displaySrc, draftKey, imgRef, loaded, maxPixels, readBytes, refused, shown])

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
    displaySrc,
    draftKey,
    mode,
    /** Call from the lightbox image's `onLoad`/`onError`: a delayed decode then initializes the brush. */
    onImageSettled: () => setLoaded(imgRef.current?.getAttribute('src') ?? null),
    ownerIsCurrent,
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
      // Never send this draft's mask on a route resolved for, or now reaching, another owner.
      if (!(await brush.ownerIsCurrent(key))) {
        onRecheck()
        settle({ kind: 'failed', message: copy.staleTarget })

        return
      }

      const result = await adapter.submitRemoval({ confirmed: supported, mask, sourceSha256: source.sha256 })

      if (result.ok) {
        settleImageRemoval(key, submitted, { image: result.image, kind: 'sent', route: result.route })
      } else if (result.code === 'source_changed') {
        // The file on disk is not the image the mask was painted on: never re-apply it, and
        // re-read the owner's file (whichever lightbox is mounted now) before any repaint.
        updateImageRemovalDraft(key, r =>
          r.sha256 === submitted.sha256 ? { ...r, doc: null, refused: submitted.sha256, sha256: null } : r
        )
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
