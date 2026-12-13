import { type KeyboardEvent, type PointerEvent, useEffect, useLayoutEffect, useRef, useState } from 'react'

import type { GraphBounds } from './canvas-layout'
import type { Position } from './model'

type Viewport = { width: number; height: number }
export type CanvasCamera = Position & { zoom: number }
export const MIN_ZOOM = 0.05
export const MAX_ZOOM = 2.5
const EMPTY = { width: 0, height: 0 }
const PAN_STEP = 64
const ZOOM_STEP = 1.2

/** Fit actual node bounds around the middle of the viewport with room for the floating controls. */
export function fitCamera(bounds: GraphBounds, size: Viewport): CanvasCamera {
  const horizontal = Math.min(96, size.width * 0.18)
  const vertical = Math.min(124, size.height * 0.22)
  const zoom = Math.max(
    MIN_ZOOM,
    Math.min(
      1,
      (size.width - horizontal) / Math.max(1, bounds.right - bounds.left),
      (size.height - vertical) / Math.max(1, bounds.bottom - bounds.top)
    )
  )
  return {
    zoom,
    x: size.width / 2 - ((bounds.left + bounds.right) / 2) * zoom,
    y: size.height / 2 - ((bounds.top + bounds.bottom) / 2) * zoom
  }
}

/** Keep the graph point under the anchor stationary when zoom changes. */
export function zoomCamera(camera: CanvasCamera, factor: number, anchor: Position): CanvasCamera {
  const zoom = Math.max(MIN_ZOOM, Math.min(MAX_ZOOM, camera.zoom * factor))
  const ratio = zoom / camera.zoom
  return { zoom, x: anchor.x + (camera.x - anchor.x) * ratio, y: anchor.y + (camera.y - anchor.y) * ratio }
}

const KEY_PAN: Record<string, Position> = {
  ArrowLeft: { x: PAN_STEP, y: 0 },
  ArrowRight: { x: -PAN_STEP, y: 0 },
  ArrowUp: { x: 0, y: PAN_STEP },
  ArrowDown: { x: 0, y: -PAN_STEP }
}

/** Hold graph coordinates stable while panning, zooming, and resizing a canvas. */
export function useCanvasCamera(initial: GraphBounds, frameRevision: number, measured: boolean) {
  const viewport = useRef<HTMLDivElement>(null)
  const lastRevision = useRef<number | undefined>(undefined)
  const gesture = useRef<{ id: number; start: Position; base: CanvasCamera } | null>(null)
  const [frame, setFrame] = useState(initial)
  const [size, setSize] = useState(EMPTY)
  const [override, setOverride] = useState<CanvasCamera>()
  const [panning, setPanning] = useState(false)
  const fitted = fitCamera(frame, size)
  const camera = override ?? fitted
  const center = { x: size.width / 2, y: size.height / 2 }

  useLayoutEffect(() => {
    if (!measured || lastRevision.current === frameRevision) {
      return
    }
    lastRevision.current = frameRevision
    setFrame(initial)
    setOverride(undefined)
  }, [initial, frameRevision, measured])

  useLayoutEffect(() => {
    const element = viewport.current
    if (!element) {
      return
    }
    const measure = () => setSize({ width: element.clientWidth, height: element.clientHeight })
    measure()
    if (typeof ResizeObserver === 'undefined') {
      return
    }
    const observer = new ResizeObserver(measure)
    observer.observe(element)
    return () => observer.disconnect()
  }, [])

  const { x, y, zoom } = fitted
  useEffect(() => {
    const element = viewport.current
    if (!element) {
      return
    }
    const wheel = (event: WheelEvent) => {
      event.preventDefault()
      const factor = event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? element.clientHeight : 1
      const bounds = element.getBoundingClientRect()
      const anchor = { x: event.clientX - bounds.left, y: event.clientY - bounds.top }
      const dx = event.deltaX * factor
      const dy = event.deltaY * factor
      const magnify = event.ctrlKey || event.metaKey
      setOverride(current => {
        const view = current ?? { x, y, zoom }
        return magnify
          ? zoomCamera(view, Math.exp(-dy * 0.003), anchor)
          : { ...view, x: view.x - (event.shiftKey ? dx || dy : dx), y: view.y - (event.shiftKey ? 0 : dy) }
      })
    }
    element.addEventListener('wheel', wheel, { passive: false })
    return () => element.removeEventListener('wheel', wheel)
  }, [x, y, zoom])

  /** Capture drags on empty canvas. A middle-button drag also pans over nodes. */
  function start(event: PointerEvent<HTMLDivElement>) {
    const overNode = (event.target as Element).closest('.workflows-node')
    if (event.button !== 1 && (event.button !== 0 || overNode)) {
      return
    }
    event.preventDefault()
    event.currentTarget.focus({ preventScroll: true })
    event.currentTarget.setPointerCapture(event.pointerId)
    gesture.current = { id: event.pointerId, start: { x: event.clientX, y: event.clientY }, base: camera }
    setPanning(true)
  }

  /** Translate the view in screen pixels so dragging feels the same at any zoom. */
  function move(event: PointerEvent<HTMLDivElement>) {
    const state = gesture.current
    if (!state || state.id !== event.pointerId) {
      return
    }
    const dx = event.clientX - state.start.x
    const dy = event.clientY - state.start.y
    if (dx || dy) {
      setOverride({ ...state.base, x: state.base.x + dx, y: state.base.y + dy })
    }
  }

  /** Clear a finished or cancelled pointer gesture without changing graph positions. */
  function stop(event: PointerEvent<HTMLDivElement>) {
    if (gesture.current?.id !== event.pointerId) {
      return
    }
    gesture.current = null
    setPanning(false)
  }

  /** Zoom from the viewport center for buttons and keyboard shortcuts. */
  function magnify(direction: 1 | -1) {
    setOverride(current => zoomCamera(current ?? fitted, ZOOM_STEP ** direction, center))
  }

  /** Fit new bounds and resume fitting on resize until the next navigation gesture. */
  function fit(bounds: GraphBounds) {
    setFrame(bounds)
    setOverride(undefined)
  }

  /** Navigate only when the viewport itself has focus, leaving step controls alone. */
  function key(event: KeyboardEvent<HTMLDivElement>, bounds: GraphBounds) {
    if (event.currentTarget !== event.target) {
      return
    }
    const pan = KEY_PAN[event.key]
    if (pan) {
      setOverride(current => {
        const view = current ?? fitted
        return { ...view, x: view.x + pan.x, y: view.y + pan.y }
      })
    } else if (event.key === '0') {
      fit(bounds)
    } else if (event.key === '+' || event.key === '=') {
      magnify(1)
    } else if (event.key === '-') {
      magnify(-1)
    } else {
      return
    }
    event.preventDefault()
  }

  return { viewport, camera, panning, start, move, stop, magnify, fit, key }
}
