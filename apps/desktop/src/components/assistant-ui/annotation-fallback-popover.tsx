import { useEffect, useLayoutEffect, useRef, useState } from 'react'
import { createPortal } from 'react-dom'

import { useI18n } from '@/i18n'
import { layoutRect, onBrowserZoomSettled } from '@/lib/browser-zoom'
import type { ResponseAnnotationOpen, ResponseAnnotations } from '@/lib/response-annotations'

const EDGE_MARGIN = 12
const GAP = 8
const FALLBACK_WIDTH = 336

interface AnchorBox {
  bottom: number
  left: number
  top: number
}

interface AnnotationFallbackPopoverProps {
  anchor: AnchorBox
  /** Outer chip element used for anchoring, disconnect detection, and click-toggle hit testing.
   *  Falls back to `opener` when omitted (saved chips where opener and chip are the same node). */
  anchorElement?: HTMLElement | null
  data: ResponseAnnotations
  onClose: (restoreFocus?: boolean) => void
  /** Control that receives focus back when the popover closes via Escape or Close. */
  opener?: HTMLElement | null
}

function clampPosition(anchor: AnchorBox, boxWidth: number, boxHeight: number) {
  const viewportWidth = window.innerWidth || 1024
  const viewportHeight = window.innerHeight || 768
  const width = Math.min(boxWidth || FALLBACK_WIDTH, Math.max(200, viewportWidth - EDGE_MARGIN * 2))
  const height = boxHeight || 220
  const above = anchor.top - height - GAP
  const below = anchor.bottom + GAP
  const top =
    above >= EDGE_MARGIN || below + height > viewportHeight - EDGE_MARGIN
      ? Math.max(EDGE_MARGIN, above)
      : Math.min(below, Math.max(EDGE_MARGIN, viewportHeight - height - EDGE_MARGIN))
  const left = Math.max(EDGE_MARGIN, Math.min(anchor.left, viewportWidth - width - EDGE_MARGIN))

  return { left, top }
}

/**
 * Built-in read-only viewer for `@annotation:` chips when no plugin consumer
 * claims `hermes:response-annotations-open` (for example after the plugin is
 * disabled or uninstalled on a saved transcript or draft).
 */
export function AnnotationFallbackPopover({
  anchor,
  anchorElement,
  data,
  onClose,
  opener
}: AnnotationFallbackPopoverProps) {
  const { t } = useI18n()
  const dialogRef = useRef<HTMLDivElement>(null)
  const onCloseRef = useRef(onClose)
  onCloseRef.current = onClose
  const targetElement = anchorElement ?? opener ?? null
  const [position, setPosition] = useState(() => clampPosition(anchor, FALLBACK_WIDTH, 220))

  useLayoutEffect(() => {
    const reposition = () => {
      if (targetElement && !targetElement.isConnected) {
        onCloseRef.current(false)

        return
      }

      const box = dialogRef.current ? layoutRect(dialogRef.current) : undefined
      const targetAnchor = targetElement ? layoutRect(targetElement) : anchor
      setPosition(clampPosition(targetAnchor, box?.width ?? FALLBACK_WIDTH, box?.height ?? 220))
    }

    reposition()
    window.addEventListener('resize', reposition)
    window.addEventListener('scroll', reposition, true)
    const unsubscribeZoom = onBrowserZoomSettled(reposition)

    return () => {
      unsubscribeZoom()
      window.removeEventListener('resize', reposition)
      window.removeEventListener('scroll', reposition, true)
    }
  }, [anchor, targetElement])

  useEffect(() => {
    dialogRef.current?.focus({ preventScroll: true })

    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key !== 'Escape') {
        return
      }

      event.preventDefault()
      event.stopPropagation()
      onCloseRef.current(true)
    }

    const onPointerDown = (event: PointerEvent) => {
      const target = event.target

      if (!(target instanceof Node)) {
        return
      }

      if (dialogRef.current?.contains(target) || targetElement?.contains(target)) {
        return
      }

      onCloseRef.current(false)
    }

    const onOtherOpen = (event: Event) => {
      const detail = (event as CustomEvent<ResponseAnnotationOpen>).detail

      // Passive hover/focus/leave notifications must not dismiss an open fallback
      // viewer while the user moves the pointer off the chip into the popover, nor
      // if a partial consumer leaves `leave` claimed after declining click-open.
      if (!detail?.interaction || (detail.interaction !== 'leave' && event.defaultPrevented)) {
        onCloseRef.current(false)
      }
    }

    document.addEventListener('keydown', onKeyDown, true)
    document.addEventListener('pointerdown', onPointerDown, true)
    window.addEventListener('hermes:response-annotations-open', onOtherOpen)

    return () => {
      document.removeEventListener('keydown', onKeyDown, true)
      document.removeEventListener('pointerdown', onPointerDown, true)
      window.removeEventListener('hermes:response-annotations-open', onOtherOpen)
    }
  }, [targetElement])

  return createPortal(
    <div
      aria-label={data.label}
      className="annotation-fallback-popover"
      data-modal-inert=""
      data-slot="annotation-fallback-preview"
      onClick={event => event.stopPropagation()}
      onDoubleClick={event => event.stopPropagation()}
      onKeyDown={event => event.stopPropagation()}
      onMouseDown={event => event.stopPropagation()}
      onPointerDown={event => event.stopPropagation()}
      ref={dialogRef}
      role="dialog"
      style={{ left: position.left, top: position.top }}
      tabIndex={-1}
    >
      <div className="annotation-fallback-header">
        <span className="annotation-fallback-title">{data.label}</span>
        <button
          aria-label={t.common.close}
          className="annotation-fallback-close"
          onClick={() => onClose(true)}
          type="button"
        >
          <svg aria-hidden="true" fill="none" stroke="currentColor" strokeWidth="1.8" viewBox="0 0 24 24">
            <path d="M6 6l12 12M18 6L6 18" />
          </svg>
        </button>
      </div>
      <ol className="annotation-fallback-list">
        {data.annotations.map(item => (
          <li className="annotation-fallback-item" key={item.id}>
            <blockquote className="annotation-fallback-quote">{item.text}</blockquote>
            {item.comment.trim() ? <p className="annotation-fallback-comment">{item.comment}</p> : null}
          </li>
        ))}
      </ol>
    </div>,
    document.body
  )
}
