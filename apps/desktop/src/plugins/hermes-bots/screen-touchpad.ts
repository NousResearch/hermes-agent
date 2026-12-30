/**
 * Touchpad mode for a bot screen on a touch device: the screen behaves like a laptop touchpad instead of a
 * touch screen. One finger moves the pointer by its relative motion (a faster swipe travels further), a tap
 * clicks, a two-finger tap or a still one-finger hold right-clicks, two fingers drag to scroll, and a tap
 * followed by a drag holds the button down (drag, select). Without it noVNC's direct touch mode clicks
 * wherever the finger lands, which on a phone-sized view of a desktop rarely hits what was meant.
 *
 * Touches are taken in the capture phase on the canvas's container and stopped there, so noVNC's own
 * gesture handler never sees them. noVNC then gets ordinary mouse and wheel events on its canvas, which also
 * move its local cursor. A button release is dispatched on `window`: noVNC's mousedown turns on its capture
 * proxy (a full-viewport layer) that only a mouseup reaching `window` releases, while its canvas handler
 * stops propagation. A release that still left the proxy up is retried on the proxy itself, since a stuck
 * proxy would block every tap on the page.
 */

export type TouchPoint = { id: number; x: number; y: number }

export type TouchpadAction =
  | { kind: 'click'; button: 0 | 2 }
  | { kind: 'move'; dx: number; dy: number }
  | { kind: 'press' }
  | { kind: 'release' }
  | { kind: 'scroll'; dx: number; dy: number }

/** CSS px a tap may wander and still be a tap; a move only starts past it. */
export const TAP_SLOP = 8
/** The longest touch that still counts as a tap. */
export const TAP_MS = 300
/** A touch starting this soon after a tap is a tap-and-drag. */
export const DRAG_ARM_MS = 350
/** A single finger held still this long right-clicks (Android's own long-press is about as long). */
export const LONG_PRESS_MS = 500
/** Wheel px per CSS px of two-finger travel (noVNC sends one wheel step per 50). */
export const SCROLL_GAIN = 1.6

/** Pointer gain for a finger speed in CSS px per ms: 1:1 when slow, up to 3x for a fast swipe. */
export function pointerGain(speed: number): number {
  return Math.min(3, Math.max(1, 1 + (speed - 0.3) * 1.6))
}

/** The gesture state machine, free of DOM: touch samples in, touchpad actions out. */
export class TouchpadGestures {
  private touches = new Map<number, { x: number; y: number }>()
  private startedAt = 0
  private lastMoveAt = 0
  private travel = 0
  private fingers = 0
  private lastTapAt = Number.NEGATIVE_INFINITY
  private dragArmed = false
  private dragging = false
  private held = false
  // The browser cancelled this gesture: nothing it does from now on clicks (see cancel()).
  private cancelled = false
  private pending = { dx: 0, dy: 0 }

  start(points: TouchPoint[], now: number): TouchpadAction[] {
    if (this.touches.size === 0) {
      this.startedAt = now
      this.lastMoveAt = now
      this.travel = 0
      this.fingers = 0
      this.held = false
      this.cancelled = false
      this.pending = { dx: 0, dy: 0 }
      this.dragArmed = now - this.lastTapAt <= DRAG_ARM_MS
    }

    for (const p of points) {
      this.touches.set(p.id, { x: p.x, y: p.y })
    }

    this.fingers = Math.max(this.fingers, this.touches.size)

    return []
  }

  /** The binder's timer, LONG_PRESS_MS after a touch began: a lone finger that has not moved right-clicks.
   *  The finger may then still move the pointer; lifting it clicks nothing more. */
  hold(now: number): TouchpadAction[] {
    const still = this.travel <= TAP_SLOP && now - this.startedAt >= LONG_PRESS_MS

    if (this.touches.size !== 1 || this.fingers !== 1 || this.held || this.dragging || this.dragArmed || !still) {
      return []
    }

    this.held = true

    return [{ button: 2, kind: 'click' }]
  }

  move(points: TouchPoint[], now: number): TouchpadAction[] {
    let dx = 0
    let dy = 0
    let seen = 0

    for (const p of points) {
      const prev = this.touches.get(p.id)

      if (prev) {
        dx += p.x - prev.x
        dy += p.y - prev.y
        seen += 1
        this.touches.set(p.id, { x: p.x, y: p.y })
      }
    }

    if (seen === 0) {
      return []
    }

    // Two or more fingers: the centroid's motion, which is the average of the moved fingers'.
    dx /= seen
    dy /= seen
    const dt = Math.max(1, now - this.lastMoveAt)
    this.lastMoveAt = now
    this.travel += Math.hypot(dx, dy)

    if (this.touches.size >= 2) {
      return this.travel > TAP_SLOP ? [{ kind: 'scroll', dx, dy }] : []
    }

    const gain = pointerGain(Math.hypot(dx, dy) / dt)
    this.pending.dx += dx * gain
    this.pending.dy += dy * gain

    if (this.travel <= TAP_SLOP) {
      return []
    }

    const actions: TouchpadAction[] = []

    if (this.dragArmed && !this.dragging) {
      this.dragging = true
      actions.push({ kind: 'press' })
    }

    actions.push({ kind: 'move', dx: this.pending.dx, dy: this.pending.dy })
    this.pending = { dx: 0, dy: 0 }

    return actions
  }

  end(points: TouchPoint[], now: number): TouchpadAction[] {
    for (const p of points) {
      this.touches.delete(p.id)
    }

    if (this.touches.size > 0) {
      return []
    }

    const tap = !this.cancelled && this.travel <= TAP_SLOP && now - this.startedAt <= TAP_MS
    let actions: TouchpadAction[] = []

    if (this.dragging) {
      actions = [{ kind: 'release' }]
      this.lastTapAt = Number.NEGATIVE_INFINITY
    } else if (this.held) {
      this.lastTapAt = Number.NEGATIVE_INFINITY
    } else if (tap && this.fingers >= 2) {
      actions = [{ kind: 'click', button: 2 }]
      this.lastTapAt = Number.NEGATIVE_INFINITY
    } else if (tap) {
      actions = [{ kind: 'click', button: 0 }]
      this.lastTapAt = now
    } else {
      this.lastTapAt = Number.NEGATIVE_INFINITY
    }

    this.dragging = false
    this.dragArmed = false
    this.held = false

    return actions
  }

  /** The browser took the touches over (a system gesture, say). A touchcancel may name only some of them, so
   *  every finger is let go here, and the gesture clicks nothing: a finger the cancel left down moves nothing
   *  and lifts without a tap. The next touch once no finger is tracked starts afresh. */
  cancel(): TouchpadAction[] {
    const actions: TouchpadAction[] = this.dragging ? [{ kind: 'release' }] : []
    this.touches.clear()
    this.cancelled = true
    this.dragging = false
    this.dragArmed = false
    this.held = false
    this.lastTapAt = Number.NEGATIVE_INFINITY

    return actions
  }
}

type CaptureDocument = Document & { captureElement?: Element | null }

function touchPoints(list: TouchList): TouchPoint[] {
  return Array.from(list, t => ({ id: t.identifier, x: t.clientX, y: t.clientY }))
}

/** Turn touches on `container` into touchpad input on the canvas `getCanvas()` returns. Returns the unbind,
 *  which also lets go of a button a drag still holds. */
export function bindTouchpad(container: HTMLElement, getCanvas: () => HTMLCanvasElement | null): () => void {
  const gestures = new TouchpadGestures()
  // The pointer, in CSS px from the canvas's top-left corner; starts at its centre.
  let pos: { x: number; y: number } | null = null
  let buttons = 0

  const at = (canvas: HTMLCanvasElement) => {
    const r = canvas.getBoundingClientRect()

    if (!pos) {
      pos = { x: r.width / 2, y: r.height / 2 }
    }

    pos.x = Math.min(Math.max(pos.x, 0), Math.max(0, r.width - 1))
    pos.y = Math.min(Math.max(pos.y, 0), Math.max(0, r.height - 1))

    return { clientX: r.left + pos.x, clientY: r.top + pos.y }
  }

  const mouse = (type: 'mousedown' | 'mousemove' | 'mouseup', button = 0) => {
    const canvas = getCanvas()

    if (!canvas) {
      return
    }

    const init = { ...at(canvas), bubbles: true, button, buttons, cancelable: true }
    const doc = container.ownerDocument as CaptureDocument
    const captured = type === 'mouseup' && Boolean(doc.captureElement)
    ;(captured ? (doc.defaultView ?? canvas) : canvas).dispatchEvent(new MouseEvent(type, init))

    if (captured && doc.captureElement) {
      doc.getElementById('noVNC_mouse_capture_elem')?.dispatchEvent(new MouseEvent('mouseup', init))
    }
  }

  const apply = (actions: TouchpadAction[]) => {
    for (const action of actions) {
      const canvas = getCanvas()

      if (!canvas) {
        return
      }

      if (action.kind === 'move') {
        at(canvas)

        if (pos) {
          pos.x += action.dx
          pos.y += action.dy
        }

        mouse('mousemove')
      } else if (action.kind === 'click') {
        buttons = action.button === 2 ? 2 : 1
        mouse('mousedown', action.button)
        buttons = 0
        mouse('mouseup', action.button)
      } else if (action.kind === 'press') {
        buttons = 1
        mouse('mousedown', 0)
      } else if (action.kind === 'release') {
        buttons = 0
        mouse('mouseup', 0)
      } else {
        canvas.dispatchEvent(
          new WheelEvent('wheel', {
            ...at(canvas),
            bubbles: true,
            cancelable: true,
            deltaMode: 0,
            deltaX: -action.dx * SCROLL_GAIN,
            deltaY: -action.dy * SCROLL_GAIN
          })
        )
      }
    }
  }

  let holdTimer: ReturnType<typeof setTimeout> | undefined

  const cancelHold = () => {
    clearTimeout(holdTimer)
    holdTimer = undefined
  }

  const handle = (event: TouchEvent) => {
    event.preventDefault()
    event.stopPropagation()
    const points = touchPoints(event.changedTouches)
    const now = event.timeStamp || performance.now()

    if (event.type === 'touchstart') {
      apply(gestures.start(points, now))
      cancelHold()
      // A finger still down and unmoved LONG_PRESS_MS later right-clicks; a move, a second finger or a lift
      // before then makes hold() a no-op. Timed on the event clock, like every other gesture decision.
      holdTimer = setTimeout(() => {
        holdTimer = undefined
        const actions = gestures.hold(now + LONG_PRESS_MS)

        if (actions.length) {
          container.ownerDocument.defaultView?.navigator.vibrate?.(12)
          apply(actions)
        }
      }, LONG_PRESS_MS)
    } else if (event.type === 'touchmove') {
      apply(gestures.move(points, now))
    } else if (event.type === 'touchend') {
      cancelHold() // a lift ends any hold: one finger lifted, or one of two (which never holds)
      apply(gestures.end(points, now))
    } else {
      cancelHold()
      apply(gestures.cancel())
    }
  }

  const options = { capture: true, passive: false }
  const types = ['touchstart', 'touchmove', 'touchend', 'touchcancel'] as const

  for (const type of types) {
    container.addEventListener(type, handle, options)
  }

  // Show the pointer where touchpad input will act.
  mouse('mousemove')

  return () => {
    cancelHold()

    for (const type of types) {
      container.removeEventListener(type, handle, options)
    }

    if (buttons) {
      buttons = 0
      mouse('mouseup', 0)
    }
  }
}
