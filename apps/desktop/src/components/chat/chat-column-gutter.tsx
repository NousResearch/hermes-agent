import { useStore } from '@nanostores/react'
import { type PointerEvent as ReactPointerEvent, useRef } from 'react'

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

/**
 * The draggable gutters beside the conversation.
 *
 * They only exist while the column is capped — an uncapped column has no edge
 * to grab, and a gutter on a full-width transcript would look like a divider
 * that does nothing. Dragging measures from the THREAD's center (not the
 * window's: side rails and panes shift the column), paints every frame through
 * the CSS variable, and commits one value on release so the store is written
 * once per gesture rather than once per pixel.
 */
export function ChatColumnGutter() {
  const { t } = useI18n()
  const width = useStore($chatColumnWidth)
  const drag = useRef<{ frame: number; next: number } | null>(null)

  if (width <= 0) {
    return null
  }

  const commit = (next: number) => {
    setChatColumnWidth(next)

    if (next !== width) {
      triggerHaptic('tap')
    }
  }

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

    const rect = thread.getBoundingClientRect()
    const centerX = rect.left + rect.width / 2
    const ceiling = Math.max(CHAT_COLUMN_WIDTH_MIN, Math.min(CHAT_COLUMN_WIDTH_MAX, rect.width))

    drag.current = { frame: 0, next: width }

    const measure = (clientX: number) => {
      const half = Math.abs(clientX - centerX)

      // Past the pane's own width there is nothing left to cap.
      return Math.round(half * 2) >= rect.width - 32 ? 0 : Math.round(half * 2)
    }

    const paint = () => {
      const state = drag.current

      if (!state) {
        return
      }

      state.frame = 0
      paintChatColumnWidth(state.next)
    }

    const move = (clientX: number) => {
      const state = drag.current

      if (!state) {
        return
      }

      const raw = measure(clientX)

      state.next = raw === 0 ? 0 : Math.min(Math.max(raw, CHAT_COLUMN_WIDTH_MIN), ceiling)

      // Coalesce to one paint per frame; pointermove can outrun the compositor.
      if (!state.frame) {
        state.frame = requestAnimationFrame(paint)
      }
    }

    const onMove = (moveEvent: PointerEvent) => move(moveEvent.clientX)

    const finish = () => {
      const state = drag.current

      drag.current = null

      if (state?.frame) {
        cancelAnimationFrame(state.frame)
      }

      element.removeEventListener('pointermove', onMove)
      element.removeEventListener('pointerup', finish)
      element.removeEventListener('pointercancel', finish)

      if (state) {
        commit(state.next)
      }
    }

    element.addEventListener('pointermove', onMove)
    element.addEventListener('pointerup', finish)
    element.addEventListener('pointercancel', finish)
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
