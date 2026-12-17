import { type PointerEvent as ReactPointerEvent, useEffect, useRef, useState } from 'react'

import { useI18n } from '@/i18n'
import { isImeComposing, isSubmitEnter } from '@/lib/ime'
import type { QuickEntryWindowAttachment } from '@/store/quick-entry'

import type { QuickEntryRegion } from '../../../electron/quick-entry-window-picker'

import { QUICK_ENTRY_SMALL_BUTTON_STYLE } from './quick-entry-window-picker'

interface Point {
  x: number
  y: number
}

const clamp01 = (value: number) => Math.min(1, Math.max(0, value))

/** The box two drag corners span, as fractions of the image. Null until it has area. */
export function regionFromCorners(a: Point, b: Point): null | QuickEntryRegion {
  const x = Math.min(a.x, b.x)
  const y = Math.min(a.y, b.y)
  const width = Math.abs(a.x - b.x)
  const height = Math.abs(a.y - b.y)

  return width > 0 && height > 0 ? { height, width, x, y } : null
}

/**
 * Drag a rectangle over the captured window to send only that part. Runs on a
 * local preview of the capture main already holds; main crops its own pixels
 * and swaps the attachment. Escape keeps the reviewed capture as it was.
 */
export function QuickEntryRegionSelect({
  attachment,
  onCancel,
  onCropped,
  open
}: {
  attachment: null | QuickEntryWindowAttachment
  onCancel: () => void
  onCropped: (attachment: QuickEntryWindowAttachment) => void
  open: boolean
}) {
  return open && attachment ? (
    <RegionSelector attachment={attachment} onCancel={onCancel} onCropped={onCropped} />
  ) : null
}

function RegionSelector({
  attachment,
  onCancel,
  onCropped
}: {
  attachment: QuickEntryWindowAttachment
  onCancel: () => void
  onCropped: (attachment: QuickEntryWindowAttachment) => void
}) {
  const copy = useI18n().t.settings.quickEntry
  const rootRef = useRef<HTMLDivElement>(null)
  const imageRef = useRef<HTMLImageElement>(null)
  const [preview, setPreview] = useState<null | string>(null)
  const [failed, setFailed] = useState(false)
  const [busy, setBusy] = useState(false)
  const [anchor, setAnchor] = useState<null | Point>(null)
  const [region, setRegion] = useState<null | QuickEntryRegion>(null)

  useEffect(() => {
    let live = true
    const api = window.hermesDesktop?.quickEntry
    void api?.setRegionMode?.(true)
    rootRef.current?.focus()
    void api
      ?.inspectWindow?.(attachment.id)
      .then(result => {
        if (live) {
          if (result.ok) {
            setPreview(result.preview)
          } else {
            setFailed(true)
          }
        }
      })
      .catch(() => live && setFailed(true))

    return () => {
      live = false
      void api?.setRegionMode?.(false)
    }
  }, [attachment.id])

  const pointAt = (event: ReactPointerEvent): null | Point => {
    const box = imageRef.current?.getBoundingClientRect()

    return box && box.width > 0 && box.height > 0
      ? { x: clamp01((event.clientX - box.left) / box.width), y: clamp01((event.clientY - box.top) / box.height) }
      : null
  }

  const attach = async () => {
    if (!region || busy) {
      return
    }

    setBusy(true)

    try {
      const result = await window.hermesDesktop?.quickEntry?.cropWindow?.(attachment.id, region)

      if (result?.ok) {
        onCropped({ id: result.attachmentId, label: result.label, preview: result.preview, region: result.region })

        return
      }
    } catch {
      // Treated like a refused crop below: the full capture stays attached.
    } finally {
      setBusy(false)
    }

    setFailed(true)
  }

  return (
    <div
      data-slot="quick-entry-region-select"
      onKeyDown={event => {
        if (isImeComposing(event)) {
          return
        }

        if (event.key === 'Escape') {
          event.preventDefault()
          event.stopPropagation()
          onCancel()
        } else if (isSubmitEnter(event)) {
          event.preventDefault()
          void attach()
        }
      }}
      ref={rootRef}
      style={{ display: 'flex', flex: 1, flexDirection: 'column', gap: 6, minHeight: 0, outline: 'none' }}
      tabIndex={-1}
    >
      <div style={{ color: 'var(--muted-foreground, #8a8a8a)', fontSize: 11 }}>
        {copy.regionSource} <span style={{ color: 'var(--foreground, #eee)' }}>{attachment.label}</span> ·{' '}
        {copy.regionHint}
      </div>
      <div style={{ alignItems: 'center', display: 'flex', flex: 1, justifyContent: 'center', minHeight: 0 }}>
        {preview ? (
          <div
            onPointerDown={event => {
              const point = pointAt(event)

              if (point) {
                event.currentTarget.setPointerCapture?.(event.pointerId)
                setAnchor(point)
                setRegion(null)
              }
            }}
            onPointerMove={event => {
              const point = anchor && pointAt(event)

              if (anchor && point) {
                setRegion(regionFromCorners(anchor, point))
              }
            }}
            onPointerUp={() => setAnchor(null)}
            style={{
              cursor: 'crosshair',
              lineHeight: 0,
              // Keeps the dimming outside the selection on the capture only.
              overflow: 'hidden',
              position: 'relative',
              touchAction: 'none'
            }}
          >
            <img
              alt=""
              draggable={false}
              ref={imageRef}
              src={preview}
              // The card keeps its label row and buttons; the capture takes the rest.
              style={{ display: 'block', maxHeight: 'calc(100vh - 110px)', maxWidth: '100%', userSelect: 'none' }}
            />
            {region ? (
              <div
                data-slot="quick-entry-region"
                style={{
                  border: '2px solid var(--ui-accent, #3b82f6)',
                  boxShadow: '0 0 0 9999px rgba(0,0,0,0.45)',
                  height: `${region.height * 100}%`,
                  left: `${region.x * 100}%`,
                  pointerEvents: 'none',
                  position: 'absolute',
                  top: `${region.y * 100}%`,
                  width: `${region.width * 100}%`
                }}
              />
            ) : null}
          </div>
        ) : null}
      </div>
      <div style={{ alignItems: 'center', display: 'flex', gap: 8, justifyContent: 'flex-end' }}>
        {failed ? (
          <span role="alert" style={{ color: 'var(--destructive, #ef4444)', flex: 1, fontSize: 11 }}>
            {copy.regionFailed}
          </span>
        ) : null}
        <button onClick={onCancel} style={QUICK_ENTRY_SMALL_BUTTON_STYLE} type="button">
          {copy.regionCancel}
        </button>
        <button
          disabled={!region || busy}
          onClick={() => void attach()}
          style={{ ...QUICK_ENTRY_SMALL_BUTTON_STYLE, opacity: region ? 1 : 0.5 }}
          type="button"
        >
          {copy.regionAttach}
        </button>
      </div>
    </div>
  )
}

/** The reviewed capture next to Send to: thumbnail, source label, Region… and remove. */
export function QuickEntryWindowChip({
  attachment,
  busy,
  onRegion,
  onRemove
}: {
  attachment: QuickEntryWindowAttachment
  busy: boolean
  onRegion: () => void
  onRemove: () => void
}) {
  const copy = useI18n().t.settings.quickEntry
  const { label, region } = attachment

  return (
    <span
      data-slot="quick-entry-window"
      style={{ alignItems: 'center', display: 'flex', gap: 6, maxWidth: 300, minWidth: 0 }}
    >
      <img
        alt=""
        src={attachment.preview}
        style={{
          border: '1px solid var(--ui-stroke-secondary, rgba(127,127,127,0.35))',
          borderRadius: 4,
          height: 24
        }}
      />
      <span
        style={{
          color: 'var(--foreground, #eee)',
          fontSize: 11,
          overflow: 'hidden',
          textOverflow: 'ellipsis',
          whiteSpace: 'nowrap'
        }}
      >
        {region ? `${label} · ${region.width}×${region.height}` : label}
      </span>
      {window.hermesDesktop?.quickEntry?.cropWindow && !region ? (
        <button disabled={busy} onClick={onRegion} style={QUICK_ENTRY_SMALL_BUTTON_STYLE} type="button">
          {copy.regionSelect}
        </button>
      ) : null}
      <button aria-label={copy.windowRemove} onClick={onRemove} style={QUICK_ENTRY_SMALL_BUTTON_STYLE} type="button">
        ×
      </button>
    </span>
  )
}
