import { useStore } from '@nanostores/react'
import { type PointerEvent as ReactPointerEvent, useEffect, useRef } from 'react'

import { useI18n } from '@/i18n'
import { triggerHaptic } from '@/lib/haptics'
import {
  $chatColumnWidth,
  CHAT_COLUMN_WIDTH_MAX,
  CHAT_COLUMN_WIDTH_MIN,
  paintChatColumnWidth,
  resetChatColumnWidth,
  setChatColumnWidth
} from '@/store/chat-column-width'

/** A gesture in flight, owned by the gutter that started it. */
interface DragSession {
  /** Pending animation frame, 0 when the last move has already been painted. */
  frame: number
  /** The width the release will commit. */
  next: number
  /** Ends the gesture: detaches listeners, drops the frame, commits or reverts. */
  end: (commit: boolean) => void
}

/**
 * The draggable gutters beside the conversation.
 *
 * Two rules carry the feel:
 *
 * - The measure comes from the THREAD's centre, not the window's. Side rails and
 *   pane splits move the column, and a window-relative number would drift away
 *   from the text it is sizing.
 * - Moves paint the CSS variable every animation frame and commit ONE store
 *   write on release, so a gesture costs one persistence write rather than one
 *   per pixel.
 *
 * They render even when the column is UNCAPPED. A full-width column still has
 * edges at the pane's sides, and dragging inward from there is the way back to a
 * readable measure without a trip to Settings — dropping the gutters at `100%`
 * would leave the widest state as the one state you cannot drag out of. The CSS
 * pins them to the edge when there is no cap (`max(0.25rem, …)`), so they stay
 * grabbable at that width.
 */
export function ChatColumnGutter() {
  const { t } = useI18n()
  const width = useStore($chatColumnWidth)
  const session = useRef<DragSession | null>(null)

  // A tile can be closed, a route changed, or a split collapsed mid-drag; ending
  // the gesture here keeps the listeners off a dead element.
  useEffect(() => () => session.current?.end(false), [])

  const onPointerDown = (event: ReactPointerEvent<HTMLDivElement>) => {
    if (event.button !== 0) {
      return
    }

    const element = event.currentTarget
    const thread = element.closest('[data-slot="thread"]')

    if (!(thread instanceof HTMLElement)) {
      return
    }

    event.preventDefault()
    element.setPointerCapture(event.pointerId)

    /**
     * A symmetric column's width from the pointer's distance to the centre.
     * `0` means "past the pane's own edge" — nothing left to cap.
     */
    const measure = (clientX: number) => {
      const rect = thread.getBoundingClientRect()
      const half = Math.abs(clientX - (rect.left + rect.width / 2))

      return half * 2 >= rect.width - 16 ? 0 : Math.round(half * 2)
    }

    const paint = () => {
      const live = session.current

      if (!live) {
        return
      }

      live.frame = 0
      paintChatColumnWidth(live.next)
    }

    const track = (clientX: number) => {
      const live = session.current

      if (!live) {
        return
      }

      // Re-read the pane every move: a drag can outlive a window resize, and a
      // stale ceiling would let the column grow past the pane or clamp early.
      const paneWidth = thread.getBoundingClientRect().width
      const ceiling = Math.max(CHAT_COLUMN_WIDTH_MIN, Math.min(CHAT_COLUMN_WIDTH_MAX, paneWidth))
      const raw = measure(clientX)

      live.next = raw === 0 ? 0 : Math.min(Math.max(raw, CHAT_COLUMN_WIDTH_MIN), ceiling)

      // One paint per frame: pointermove outruns the compositor.
      if (!live.frame) {
        live.frame = requestAnimationFrame(paint)
      }
    }

    const onMove = (moveEvent: PointerEvent) => track(moveEvent.clientX)

    function onRelease() {
      end(true)
    }

    function end(commit: boolean) {
      const live = session.current

      session.current = null
      element.removeEventListener('pointermove', onMove)
      element.removeEventListener('pointerup', onRelease)
      element.removeEventListener('pointercancel', onRelease)

      if (!live) {
        return
      }

      if (live.frame) {
        cancelAnimationFrame(live.frame)
      }

      if (!commit) {
        // Cancelled: put the committed value back on screen.
        paintChatColumnWidth($chatColumnWidth.get())

        return
      }

      if (live.next !== width) {
        triggerHaptic('tap')
      }

      setChatColumnWidth(live.next)
    }

    session.current = { end, frame: 0, next: width }

    element.addEventListener('pointermove', onMove)
    element.addEventListener('pointerup', onRelease)
    element.addEventListener('pointercancel', onRelease)
  }

  const gutter = (side: 'left' | 'right') => (
    <div
      aria-hidden
      className="chat-column-gutter"
      data-side={side}
      data-slot="chat-column-gutter"
      key={side}
      onDoubleClick={() => {
        triggerHaptic('selection')
        resetChatColumnWidth()
      }}
      onPointerDown={onPointerDown}
      title={t.settings.appearance.chatWidthDragHint}
    />
  )

  return (
    <>
      {gutter('left')}
      {gutter('right')}
    </>
  )
}
