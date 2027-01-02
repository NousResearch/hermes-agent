import {
  type CSSProperties,
  type PointerEvent as ReactPointerEvent,
  useCallback,
  useEffect,
  useLayoutEffect,
  useRef,
  useState
} from 'react'

import { isSmartZoomWheel } from '@/lib/trackpad-gestures'

interface Transform {
  scale: number
  x: number
  y: number
}

// Mobile Safari/Chrome can reject pointer capture (the pointer is already gone
// or was never capturable); capture is an enhancement, never a hard failure.
function capturePointer(element: Element, pointerId: number) {
  try {
    element.setPointerCapture?.(pointerId)
  } catch {
    // Best-effort: the gesture still tracks through the pointer events.
  }
}

function releasePointer(element: Element, pointerId: number) {
  try {
    element.releasePointerCapture?.(pointerId)
  } catch {
    // Best-effort: an already-released capture throws NotFoundError.
  }
}

const MIN_SCALE = 0.25
const MAX_SCALE = 8
const WHEEL_STEP = 1.1
const BUTTON_STEP = 1.25
// Breathing room around fitted content. Vertical clears the floating toolbar
// at the stage's bottom edge; symmetric so the grid centering stays exact.
const FIT_INSET_X = 32
const FIT_INSET_Y = 64
// A fitted diagram can shrink far below the interactive zoom-out floor, so
// surfaces that fit content (see `setContentEl`) pass this via `minScale`.
export const FIT_MIN_SCALE = 0.05
// Pointer travel (px) below which a single-pointer gesture counts as a click
// rather than a pan. Lets consumers (e.g. an image lightbox) close on a clean
// click while still panning after a real drag.
const DRAG_THRESHOLD = 4
// Horizontal two-finger travel (px) that counts as one swipe, and the quiet
// time that ends a swipe gesture so a single flick steps exactly once.
const SWIPE_DISTANCE = 80
const SWIPE_IDLE_MS = 250

// One trackpad gesture, shared by every viewer: a swipe that steps to the next
// image lands on a NEW viewer (its own hook instance) while the same gesture
// keeps sending wheel events. Per-instance state would forget it already
// stepped and skip another image every 80px.
const swipeGesture: { dx: number; fired: boolean; timer: null | number } = { dx: 0, fired: false, timer: null }

interface UseZoomPanOptions {
  enabled?: boolean
  maxScale?: number
  minScale?: number
  /** A horizontal two-finger swipe: `1` = toward the next item, `-1` = previous. */
  onSwipe?: (direction: -1 | 1) => void
}

/**
 * Headless pan/zoom transform shared by every zoomable surface (image lightbox,
 * diagram/artifact viewer, …). Wheel zooms toward the cursor, drag pans,
 * two-finger pinch zooms + pans, and the +/- buttons zoom toward centre. When
 * a content element is registered via `setContentEl`, the initial view fits
 * the content into the stage (never upscaling).
 *
 * The wheel listener is attached natively (non-passive) so `preventDefault`
 * actually stops the page/dialog from scrolling underneath, which a React
 * `onWheel` (passive at the root) cannot do.
 *
 * `moved` reports whether the current gesture moved (pan/pinch) vs. a clean
 * click, so callers can gate click-to-dismiss on it.
 */
export function useZoomPan<T extends HTMLElement = HTMLElement>(options: UseZoomPanOptions = {}) {
  const { enabled = true, minScale = MIN_SCALE, maxScale = MAX_SCALE, onSwipe } = options
  const clamp = useCallback((scale: number) => Math.min(maxScale, Math.max(minScale, scale)), [minScale, maxScale])

  const ref = useRef<T>(null)
  // The surface node as state, not just a ref: the surface may mount AFTER
  // `enabled` flips (the lightbox img renders inside a dialog portal, a commit
  // later than the open flag). An effect keyed on [enabled] alone would capture
  // a null ref and never attach the native wheel listener. Re-rendering on
  // mount re-runs that effect with the node in hand. It doubles as the fit
  // stage when a content element is registered.
  const [node, setNode] = useState<T | null>(null)

  const refCallback = useCallback((instance: T | null) => {
    ref.current = instance
    setNode(instance)
  }, [])

  const [transform, setTransform] = useState<Transform>({ scale: 1, x: 0, y: 0 })
  const [panning, setPanning] = useState(false)
  const [moved, setMoved] = useState(false)

  // Track active pointers for drag (1) and pinch (2), plus the in-flight drag
  // anchor and the pinch baseline.
  const drag = useRef<{ x: number; y: number; startX: number; startY: number } | null>(null)
  const pointers = useRef(new Map<number, { x: number; y: number }>())
  const pinch = useRef<{ dist: number; midX: number; midY: number } | null>(null)

  // The content wrapper the fit path measures (see fit). Null on surfaces
  // that zoom their only child directly (image lightbox), which opt out of
  // fitting.
  const [contentEl, setContentEl] = useState<HTMLDivElement | null>(null)

  // Zoom toward (cx, cy), measured from the surface centre, keeping that point fixed.
  const zoomAt = useCallback(
    (factor: number, cx = 0, cy = 0) => {
      setTransform(prev => {
        const scale = clamp(prev.scale * factor)
        const k = scale / prev.scale

        return { scale, x: cx - k * (cx - prev.x), y: cy - k * (cy - prev.y) }
      })
    },
    [clamp]
  )

  // Shrink the content so it fits the stage, inset from its edges, and never
  // upscale it. The stage grid centers the content, so the fit transform needs
  // no translation. Content with no measurable size yet (async render, e.g.
  // mermaid) stays as-is — a zero scale would blank the overlay instead of
  // waiting for geometry.
  const fit = useCallback(() => {
    if (!node || !contentEl) {
      return
    }

    const availableW = node.clientWidth - FIT_INSET_X * 2
    const availableH = node.clientHeight - FIT_INSET_Y * 2
    const contentW = contentEl.scrollWidth
    const contentH = contentEl.scrollHeight

    if (availableW <= 0 || availableH <= 0 || contentW <= 0 || contentH <= 0) {
      return
    }

    const scale = Math.min(availableW / contentW, availableH / contentH, 1)

    setTransform({ scale: clamp(scale), x: 0, y: 0 })
  }, [clamp, contentEl, node])

  // Manual zoom/pan opts out of refitting until reset; while the view is still
  // the fitted one, stage or content resizes (dialog resize, async SVG
  // appearing, window resize) re-fit instead of stranding a zoomed view.
  const fittedRef = useRef(true)

  const fitIfFitted = useCallback(() => {
    if (fittedRef.current) {
      fit()
    }
  }, [fit])

  // The overlay lives in a portal that mounts its DOM in a later commit than
  // the hook consumer, so node state (not object refs) drives the
  // subscription: attaching the nodes re-runs this effect and the fit rides
  // the observer's spec-guaranteed first delivery once geometry exists.
  useLayoutEffect(() => {
    if (!node || !contentEl || typeof ResizeObserver === 'undefined') {
      return
    }

    const observer = new ResizeObserver(fitIfFitted)

    observer.observe(node)
    observer.observe(contentEl)

    return () => observer.disconnect()
  }, [contentEl, fitIfFitted, node])

  const reset = useCallback(() => {
    pointers.current.clear()
    drag.current = null
    pinch.current = null
    setTransform({ scale: 1, x: 0, y: 0 })
    setMoved(false)
    setPanning(false)
    fittedRef.current = true
    // Refit when a content element is registered; surfaces without one (the
    // image lightbox) keep the identity view.
    fit()
  }, [fit])

  // Disabling the surface (lightbox closed) must not leave a gesture in flight:
  // the next open would otherwise see stale pointers from the last gesture.
  // This clears gesture refs rather than mirroring a reactive value.
  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref
  useEffect(() => {
    if (enabled) {
      return
    }

    pointers.current.clear()
    drag.current = null
    pinch.current = null
    setPanning(false)
  }, [enabled])

  // The toolbar buttons zoom about the stage centre, which is zoomAt's origin
  // (0, 0). Passing the half-size here zoomed about the bottom-right corner,
  // so every press slid the content down and to the right.
  const zoomIn = useCallback(() => {
    fittedRef.current = false
    zoomAt(BUTTON_STEP)
  }, [zoomAt])

  const zoomOut = useCallback(() => {
    fittedRef.current = false
    zoomAt(1 / BUTTON_STEP)
  }, [zoomAt])

  // A horizontal two-finger swipe (trackpad) is navigation, not zoom: it
  // steps once per gesture when the caller listens, and otherwise does nothing.
  const onHorizontalWheel = useCallback(
    (deltaX: number) => {
      const state = swipeGesture

      if (state.timer !== null) {
        window.clearTimeout(state.timer)
      }

      state.timer = window.setTimeout(() => {
        Object.assign(swipeGesture, { dx: 0, fired: false, timer: null })
      }, SWIPE_IDLE_MS)

      if (state.fired || !onSwipe) {
        return
      }

      state.dx += deltaX

      if (Math.abs(state.dx) >= SWIPE_DISTANCE) {
        state.fired = true
        onSwipe(state.dx > 0 ? 1 : -1)
      }
    },
    [onSwipe]
  )

  // Native, non-passive wheel so we can preventDefault page scroll. Attached to
  // the surface node (ref) only while the viewer is enabled, so it never
  // hijacks wheel events when the lightbox/dialog is closed. The handler's
  // `fittedRef.current = false` is not an atom-mirror — a one-way gesture flag
  // marking the view as manually zoomed.
  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref
  useEffect(() => {
    if (!node || !enabled) {
      return
    }

    const onWheel = (event: WheelEvent) => {
      event.preventDefault()

      // macOS smart zoom (two-finger double-tap) → fitted view, not zoom-in.
      if (isSmartZoomWheel(event)) {
        reset()

        return
      }

      // A pinch arrives as a ctrl+wheel and always zooms; a sideways scroll is a swipe.
      if (!event.ctrlKey && Math.abs(event.deltaX) > Math.abs(event.deltaY)) {
        onHorizontalWheel(event.deltaX)

        return
      }

      fittedRef.current = false

      const rect = node.getBoundingClientRect()
      const cx = event.clientX - rect.left - rect.width / 2
      const cy = event.clientY - rect.top - rect.height / 2

      zoomAt(event.deltaY < 0 ? WHEEL_STEP : 1 / WHEEL_STEP, cx, cy)
    }

    node.addEventListener('wheel', onWheel, { passive: false })

    return () => node.removeEventListener('wheel', onWheel)
  }, [enabled, node, onHorizontalWheel, reset, zoomAt])

  // Re-anchor the pinch baseline from whichever two pointers remain after a
  // third finger lifts, so the next move does not jump back to the old pair.
  const rebaselinePinch = useCallback(() => {
    const pair = [...pointers.current.values()]

    if (pair.length < 2) {
      pinch.current = null

      return
    }

    const [a, b] = pair
    pinch.current = {
      dist: Math.hypot(a.x - b.x, a.y - b.y),
      midX: (a.x + b.x) / 2,
      midY: (a.y + b.y) / 2
    }
  }, [])

  // An uncaptured pointer that leaves the surface would otherwise stay in
  // `pointers` and turn the next touch into a phantom pinch.
  const onPointerLeave = useCallback(
    (event: ReactPointerEvent<T>) => {
      if (event.currentTarget.hasPointerCapture?.(event.pointerId)) {
        return
      }

      if (!pointers.current.delete(event.pointerId)) {
        return
      }

      if (pointers.current.size >= 2) {
        drag.current = null
        rebaselinePinch()
      } else if (pointers.current.size === 1) {
        const [only] = [...pointers.current.values()]
        drag.current = { x: only.x, y: only.y, startX: only.x, startY: only.y }
        pinch.current = null
      } else {
        drag.current = null
        pinch.current = null
        setPanning(false)
      }
    },
    [rebaselinePinch]
  )

  const onPointerDown = useCallback(
    (event: ReactPointerEvent<T>) => {
      capturePointer(event.currentTarget, event.pointerId)
      pointers.current.set(event.pointerId, { x: event.clientX, y: event.clientY })
      setMoved(false)
      fittedRef.current = false

      if (pointers.current.size === 1) {
        drag.current = { x: event.clientX, y: event.clientY, startX: event.clientX, startY: event.clientY }
        pinch.current = null
      } else if (pointers.current.size === 2) {
        rebaselinePinch()
        drag.current = null
      }
    },
    [rebaselinePinch]
  )

  const onPointerMove = useCallback(
    (event: ReactPointerEvent<T>) => {
      if (!pointers.current.has(event.pointerId)) {
        return
      }

      pointers.current.set(event.pointerId, { x: event.clientX, y: event.clientY })

      const node = ref.current

      if (!node) {
        return
      }

      const rect = node.getBoundingClientRect()
      const originX = rect.width / 2
      const originY = rect.height / 2

      if (pointers.current.size >= 2 && pinch.current) {
        const [a, b] = [...pointers.current.values()]
        const dist = Math.hypot(a.x - b.x, a.y - b.y)
        const midX = (a.x + b.x) / 2
        const midY = (a.y + b.y) / 2
        // Snapshot the previous pinch baseline BEFORE scheduling the transform
        // update: React may run the updater during a later render, after
        // pointerup/pointercancel has already nulled `pinch.current`.
        const prev = pinch.current
        const factor = prev.dist > 0 && dist > 0 ? dist / prev.dist : 1
        // Focal points relative to the surface centre. The image point under
        // the previous midpoint (prevF) must land under the new midpoint (f),
        // the same anchor mapping `zoomAt` uses.
        const prevFx = prev.midX - rect.left - originX
        const prevFy = prev.midY - rect.top - originY
        const fx = midX - rect.left - originX
        const fy = midY - rect.top - originY

        setTransform(current => {
          const scale = clamp(current.scale * factor)
          const k = scale / current.scale

          return {
            scale,
            x: fx - k * (prevFx - current.x),
            y: fy - k * (prevFy - current.y)
          }
        })

        pinch.current = { dist, midX, midY }
        setMoved(true)

        return
      }

      if (pointers.current.size === 1 && drag.current) {
        const dx = event.clientX - drag.current.x
        const dy = event.clientY - drag.current.y

        if (Math.hypot(event.clientX - drag.current.startX, event.clientY - drag.current.startY) > DRAG_THRESHOLD) {
          setMoved(true)
        }

        setTransform(prev => ({ ...prev, x: prev.x + dx, y: prev.y + dy }))
        drag.current = { ...drag.current, x: event.clientX, y: event.clientY }
      }
    },
    [clamp]
  )

  const onPointerUp = useCallback(
    (event: ReactPointerEvent<T>) => {
      releasePointer(event.currentTarget, event.pointerId)
      pointers.current.delete(event.pointerId)
      setPanning(false)

      if (pointers.current.size === 1) {
        // Lifting one finger of a pinch continues as a single-finger pan.
        const [only] = [...pointers.current.values()]
        drag.current = { x: only.x, y: only.y, startX: only.x, startY: only.y }
        setMoved(true)
        pinch.current = null
      } else if (pointers.current.size >= 2) {
        drag.current = null
        rebaselinePinch()
      } else {
        drag.current = null
        pinch.current = null
      }
    },
    [rebaselinePinch]
  )

  // A canceled pointer (the browser steals the gesture for scroll/selection,
  // or a touch is interrupted) must get the same cleanup as completion. Without
  // it the stale entry in `pointers` makes the next pointerdown look like a
  // pinch with old coordinates.
  const onPointerCancel = useCallback(
    (event: ReactPointerEvent<T>) => {
      releasePointer(event.currentTarget, event.pointerId)
      pointers.current.delete(event.pointerId)

      if (pointers.current.size <= 1) {
        drag.current = null
        pinch.current = null
        setPanning(false)
        setMoved(false)
      } else {
        drag.current = null
        rebaselinePinch()
      }
    },
    [rebaselinePinch]
  )

  const style: CSSProperties = {
    transform: `translate(${transform.x}px, ${transform.y}px) scale(${transform.scale})`
  }

  return {
    moved,
    panning,
    ref: refCallback,
    reset,
    scale: transform.scale,
    setContentEl,
    stageProps: {
      onPointerCancel,
      onPointerDown,
      onPointerLeave,
      onPointerMove,
      onPointerUp
    },
    style,
    zoomIn,
    zoomOut
  }
}
