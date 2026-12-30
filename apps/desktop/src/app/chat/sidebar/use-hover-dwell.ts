import { type PointerEvent, useCallback, useEffect, useRef } from 'react'

// Dwell before firing: long enough that sweeping the pointer across the rail
// or a session list doesn't fire for every element passed through, short
// enough to beat the click by hundreds of ms.
export const HOVER_DWELL_MS = 120

// How far a resting hand may drift before `rest` counts it as moving on.
const REST_SLOP_PX = 6

/**
 * pointerenter/pointerleave/pointermove handlers that call `onDwell` once per
 * visit, after a short hover dwell.
 *
 * `pointerenter` alone is not intent: virtualized session lists and running-arc
 * re-renders fire it when a *stationary* cursor sits over the sidebar and
 * another row slides under the pointer (#100548). Arm on enter, start the dwell
 * only after a real pointermove on that visit, cancel on leave. Consumers merge
 * these with their own pointer handlers.
 *
 * `rest` also starts the dwell over while the pointer keeps travelling, so a
 * slow pass down a list fires for no row it crosses.
 */
export function useHoverDwell(onDwell: () => void, { rest = false }: { rest?: boolean } = {}) {
  const timer = useRef<null | number>(null)
  const armed = useRef(false)
  const restedAt = useRef({ x: 0, y: 0 })
  const onDwellRef = useRef(onDwell)
  onDwellRef.current = onDwell

  const cancelDwell = useCallback(() => {
    armed.current = false

    if (timer.current != null) {
      clearTimeout(timer.current)
      timer.current = null
    }
  }, [])

  useEffect(() => cancelDwell, [cancelDwell])

  const armDwell = useCallback(() => {
    cancelDwell()
    armed.current = true
  }, [cancelDwell])

  const noteDwellMove = useCallback((event?: PointerEvent) => {
    if (!armed.current) {
      return
    }

    const at = { x: event?.clientX ?? 0, y: event?.clientY ?? 0 }

    if (timer.current != null) {
      if (!rest || Math.hypot(at.x - restedAt.current.x, at.y - restedAt.current.y) <= REST_SLOP_PX) {
        return
      }

      clearTimeout(timer.current)
    }

    restedAt.current = at
    timer.current = window.setTimeout(() => {
      timer.current = null
      armed.current = false
      onDwellRef.current()
    }, HOVER_DWELL_MS)
  }, [rest])

  return { armDwell, cancelDwell, noteDwellMove }
}
