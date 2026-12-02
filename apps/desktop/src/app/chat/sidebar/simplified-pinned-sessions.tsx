import { useStore } from '@nanostores/react'
import type { ComponentProps, KeyboardEvent as ReactKeyboardEvent, PointerEvent as ReactPointerEvent } from 'react'
import { useCallback, useRef } from 'react'

import { FadeScroll } from '@/components/ui/fade-scroll'
import { useI18n } from '@/i18n'
import { $portalPinnedSectionHeight, $portalPinnedSectionOpen } from '@/store/agent-sidebar-preferences'
import { recordIaAction } from '@/store/ia-metrics'

import { PortalSectionHeader } from './portal/portal-section-header'
import { SimplifiedSessionList } from './simplified-session-list'

// Pinned keeps at least its caption plus one row; Agents below keeps its own 6rem floor.
export const PINNED_MIN_HEIGHT_PX = 72
const AGENTS_MIN_HEIGHT_PX = 96
const KEY_STEP_PX = 16

/** Clamp a dragged Pinned height to [caption + one row, column − Agents' floor − the gap]. */
export function clampPinnedHeight(height: number, columnHeight: number, gap = 0): number {
  const max = Math.max(PINNED_MIN_HEIGHT_PX, columnHeight - AGENTS_MIN_HEIGHT_PX - gap)

  return Math.round(Math.min(max, Math.max(PINNED_MIN_HEIGHT_PX, height)))
}

function columnMetrics(section: HTMLElement | null): { gap: number; height: number } {
  const column = section?.closest<HTMLElement>('.portal-sidebar-sections')

  if (!column) {
    return { gap: 0, height: Number.POSITIVE_INFINITY }
  }

  return { gap: Number.parseFloat(getComputedStyle(column).rowGap) || 0, height: column.clientHeight }
}

/** The drag strip on Pinned's bottom edge, centred in the gap above Agents. Drag to resize,
 *  arrow keys nudge, double-click returns to the stock cap. */
function PinnedResizeHandle({ label, sectionRef }: { label: string; sectionRef: { current: HTMLElement | null } }) {
  const start = useCallback(
    (event: ReactPointerEvent<HTMLDivElement>) => {
      if (event.button !== 0) {
        return
      }

      event.preventDefault()

      const handle = event.currentTarget
      const pointerId = event.pointerId
      const startY = event.clientY
      // From what is on screen, never the stored cap: a cap taller than the rows would otherwise
      // leave a dead zone before the edge starts to follow the pointer.
      const startHeight = sectionRef.current?.getBoundingClientRect().height ?? 0
      const { gap, height: columnHeight } = columnMetrics(sectionRef.current)
      const previousCursor = document.body.style.cursor
      const previousUserSelect = document.body.style.userSelect

      handle.setPointerCapture?.(pointerId)
      document.body.style.cursor = 'row-resize'
      document.body.style.userSelect = 'none'

      const move = (moveEvent: PointerEvent) => {
        $portalPinnedSectionHeight.set(clampPinnedHeight(startHeight + moveEvent.clientY - startY, columnHeight, gap))
      }

      const finish = () => {
        window.removeEventListener('pointermove', move, true)
        window.removeEventListener('pointerup', finish, true)
        window.removeEventListener('pointercancel', finish, true)
        document.body.style.cursor = previousCursor
        document.body.style.userSelect = previousUserSelect
        handle.releasePointerCapture?.(pointerId)
      }

      window.addEventListener('pointermove', move, true)
      window.addEventListener('pointerup', finish, true)
      window.addEventListener('pointercancel', finish, true)
    },
    [sectionRef]
  )

  const nudge = useCallback(
    (event: ReactKeyboardEvent<HTMLDivElement>) => {
      const delta = event.key === 'ArrowUp' ? -KEY_STEP_PX : event.key === 'ArrowDown' ? KEY_STEP_PX : 0

      if (!delta) {
        return
      }

      event.preventDefault()
      event.stopPropagation()
      const current = sectionRef.current?.getBoundingClientRect().height ?? 0
      const { gap, height } = columnMetrics(sectionRef.current)
      $portalPinnedSectionHeight.set(clampPinnedHeight(current + delta, height, gap))
    },
    [sectionRef]
  )

  return (
    <div
      aria-label={label}
      aria-orientation="horizontal"
      className="portal-pinned-resize"
      data-testid="portal-pinned-resize"
      onDoubleClick={() => $portalPinnedSectionHeight.set(null)}
      onKeyDown={nudge}
      onPointerDown={start}
      role="separator"
      tabIndex={0}
      title={label}
    />
  )
}

/** Pinned is drawn only while it holds rows (HADESK-132); an empty one is the sidebar's own drop
 *  shelf (see PortalPinnedShelf). */
export function SimplifiedPinnedSessions(props: ComponentProps<typeof SimplifiedSessionList>) {
  const { t } = useI18n()
  const pinsOpen = useStore($portalPinnedSectionOpen)
  const height = useStore($portalPinnedSectionHeight)
  const sectionRef = useRef<HTMLElement | null>(null)
  const resized = pinsOpen && height !== null

  return (
    <section
      aria-label={t.sidebar.pinned}
      className="portal-section"
      data-open={pinsOpen}
      data-resized={resized ? '' : undefined}
      data-session-pin-drop=""
      data-slot="pinned-section"
      ref={sectionRef}
      // A dragged height replaces the stock 45% cap; the column's flexbox still shrinks it when
      // the window gets shorter than what was dragged.
      style={resized ? { maxHeight: height } : undefined}
    >
      <PortalSectionHeader
        label={t.sidebar.pinned}
        onToggle={() => {
          recordIaAction(pinsOpen ? 'ia.section.pinned_collapsed' : 'ia.section.pinned_expanded')
          $portalPinnedSectionOpen.set(!pinsOpen)
        }}
        open={pinsOpen}
      />
      {pinsOpen && (
        <FadeScroll className="portal-section-scroll" maxHeight="none">
          <SimplifiedSessionList {...props} showAgent />
        </FadeScroll>
      )}
      {pinsOpen && <PinnedResizeHandle label={t.sidebar.resizePinned} sectionRef={sectionRef} />}
    </section>
  )
}
