import { useContext, useLayoutEffect, useRef } from 'react'

import { useReducedMotion } from '@/app/chat/sidebar/portal/portal-sidebar-motion'
import { PaneVisibleContext } from '@/components/pane-shell/pane-visibility'
import { createBudgetedLoop } from '@/lib/budgeted-loop'

import { type AgentTrace, lastHeardAt, LIVE_WINDOW_MS, traceClock } from './agent-trace-model'
import { paintTraces, PULSE_MS, type TraceInk, type TraceLane } from './agent-trace-paint'

export interface TraceRow {
  failed: boolean
  id: string
  parentId?: string
  trace?: AgentTrace
}

const FPS = 30
/** Once it scrolls, between pulses the line creeps about a pixel a second: a few paints a second are enough. */
const CALM_PAINT_MS = 250
const ZOOM_MS = 700
/** Past this the browser may refuse the bitmap; a very long list is drawn coarser instead. */
const MAX_BITMAP_PX = 8_192

/** Canvas cannot read custom properties, so the sheet hands the three inks over as resolved colours. */
function readInk(canvas: HTMLCanvasElement): TraceInk {
  const style = getComputedStyle(canvas)

  return { line: style.color, strong: style.outlineColor, warm: style.textDecorationColor }
}

interface Box {
  height: number
  rows: Map<string, number>
  width: number
}

/** Each row's centre line, measured from its lane cell so wrapped or opened rows stay aligned. */
function measure(list: HTMLElement, canvas: HTMLCanvasElement): Box | null {
  const lanes = [...list.querySelectorAll<HTMLElement>('[data-trace-lane]')]
  const origin = list.getBoundingClientRect()
  const first = lanes[0]?.getBoundingClientRect()

  if (!first?.width) {
    return null
  }

  const box = { height: origin.height, rows: new Map<string, number>(), width: first.width }

  for (const lane of lanes) {
    const rect = lane.getBoundingClientRect()
    box.rows.set(lane.dataset.traceLane ?? '', Math.round(rect.top - origin.top + rect.height * 0.72) + 0.5)
  }

  const scale = Math.min(window.devicePixelRatio || 1, MAX_BITMAP_PX / Math.max(1, box.height))
  canvas.style.left = `${first.left - origin.left}px`
  canvas.style.width = `${box.width}px`
  canvas.style.height = `${box.height}px`
  canvas.width = Math.round(box.width * scale)
  canvas.height = Math.round(box.height * scale)
  canvas.getContext('2d')?.setTransform(scale, 0, 0, scale, 0, 0)

  return box
}

interface TraceView {
  dispose: () => void
  update: (rows: readonly TraceRow[]) => void
}

/** Runs the drawing for one list. It parks when nobody works and off screen, and wakes on any change. */
function mountTrace(list: HTMLElement, canvas: HTMLCanvasElement, ctx: CanvasRenderingContext2D, still: boolean): TraceView {
  let rows: readonly (TraceRow & { trace: AgentTrace })[] = []
  let box: Box | null = null
  let ink: TraceInk | null = null
  let onScreen = true
  let paintedAt = 0
  let drawn = false
  let stoppedAt: null | number = null
  let liveWindowMs = 0
  let parked = false

  const laneOf = (row: TraceRow & { trace: AgentTrace }): TraceLane[] => {
    const y = box?.rows.get(row.id)
    const parentY = row.parentId ? box?.rows.get(row.parentId) : undefined

    return y === undefined ? [] : [{ failed: row.failed, parentY, trace: row.trace, y }]
  }

  const draw = () => {
    const now = Date.now()
    box ??= measure(list, canvas)
    parked = true

    if (!box || !rows.length) {
      return
    }

    const clock = traceClock(
      rows.map(row => row.trace),
      now
    )

    // The run just ended: ease from the live window out to the whole run.
    stoppedAt = clock.live ? null : (stoppedAt ?? (liveWindowMs && !still ? now : 0))
    liveWindowMs = clock.live ? clock.windowMs : liveWindowMs
    const zoom = stoppedAt ? Math.min(1, (now - stoppedAt) / ZOOM_MS) : 1
    parked = still || (!clock.live && zoom === 1)

    const calm =
      clock.live &&
      !still &&
      clock.windowMs === LIVE_WINDOW_MS &&
      !rows.some(row => now - lastHeardAt(row.trace) < PULSE_MS)

    if (calm && now - paintedAt < CALM_PAINT_MS) {
      return
    }

    if (zoom < 1) {
      clock.windowMs = liveWindowMs * (clock.windowMs / liveWindowMs) ** (1 - (1 - zoom) ** 3)
    }

    paintedAt = now
    drawn = true
    ink ??= readInk(canvas)
    paintTraces(ctx, rows.flatMap(laneOf), { clock, height: box.height, ink, still, width: box.width })
  }

  const loop = createBudgetedLoop(draw, { fps: FPS, idleWhen: () => parked || !onScreen })

  const invalidate = () => {
    box = null
    ink = null
    paintedAt = 0
    // Else a frame inside the paint budget parks the loop again before it has drawn the change.
    parked = false
    loop.wake()
  }

  const size = new ResizeObserver(invalidate)
  size.observe(list)

  const seen = new IntersectionObserver(([entry]) => {
    onScreen = entry?.isIntersecting ?? true
    loop.wake()
  })

  seen.observe(list)

  const theme = new MutationObserver(invalidate)
  theme.observe(document.documentElement, { attributeFilter: ['class', 'style', 'data-shell', 'data-portal-accent'] })

  return {
    dispose: () => {
      size.disconnect()
      seen.disconnect()
      theme.disconnect()
      loop.dispose()
    },
    update: next => {
      rows = next.filter((row): row is TraceRow & { trace: AgentTrace } => Boolean(row.trace))
      invalidate()

      // The first lines belong to the list's first frame: a card the chat mounts anew must not blink.
      if (!drawn) {
        draw()
      }
    }
  }
}

/**
 * The live lines of a task list: every pulse is one tool call, every branch an
 * agent that another one started. Decorative: each row says the same in words.
 * It sleeps when nobody works, off screen and in a hidden tab.
 */
export function AgentTraceCanvas({ rows }: { rows: readonly TraceRow[] }) {
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const viewRef = useRef<null | TraceView>(null)
  const visible = useContext(PaneVisibleContext)
  const still = useReducedMotion()

  useLayoutEffect(() => {
    const canvas = canvasRef.current
    const list = canvas?.closest('ul')
    const ctx = canvas?.getContext('2d')

    if (!canvas || !list || !ctx || !visible) {
      return
    }

    const view = mountTrace(list, canvas, ctx, still)
    viewRef.current = view

    return () => {
      viewRef.current = null
      view.dispose()
    }
  }, [still, visible])

  // Also after a remount above, which starts with no rows.
  useLayoutEffect(() => viewRef.current?.update(rows), [rows, still, visible])

  return (
    <li aria-hidden className="agent-trace-clip" role="presentation">
      <canvas className="agent-trace-canvas" data-slot="aui_agent-trace" ref={canvasRef} />
    </li>
  )
}
