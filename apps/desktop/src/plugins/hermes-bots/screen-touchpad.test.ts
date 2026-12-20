// @vitest-environment jsdom
/**
 * Touchpad mode: the gesture state machine, and its DOM side (touches stopped before noVNC's own gesture
 * handler, mouse and wheel events on the canvas, and button releases that let go of noVNC's mouse capture).
 */

import { afterEach, describe, expect, it, vi } from 'vitest'

import { bindTouchpad, LONG_PRESS_MS, TouchpadGestures } from './screen-touchpad'

const p = (id: number, x: number, y: number) => ({ id, x, y })

describe('TouchpadGestures', () => {
  it('clicks on a tap without moving the pointer', () => {
    const g = new TouchpadGestures()

    expect(g.start([p(1, 100, 100)], 0)).toEqual([])
    expect(g.move([p(1, 103, 101)], 50)).toEqual([])
    expect(g.end([p(1, 103, 101)], 120)).toEqual([{ button: 0, kind: 'click' }])
  })

  it('moves the pointer by the finger, including the motion held back inside the tap slop', () => {
    const g = new TouchpadGestures()
    g.start([p(1, 0, 0)], 0)

    expect(g.move([p(1, 5, 0)], 100)).toEqual([])
    expect(g.move([p(1, 15, 0)], 200)).toEqual([{ dx: 15, dy: 0, kind: 'move' }])
    expect(g.end([p(1, 15, 0)], 300)).toEqual([])
  })

  it('takes a fast swipe further than the finger went', () => {
    const g = new TouchpadGestures()
    g.start([p(1, 0, 0)], 0)

    expect(g.move([p(1, 40, 0)], 10)).toEqual([{ dx: 120, dy: 0, kind: 'move' }])
  })

  it('right-clicks on a two-finger tap', () => {
    const g = new TouchpadGestures()
    g.start([p(1, 10, 10)], 0)
    g.start([p(2, 60, 10)], 20)

    expect(g.end([p(1, 10, 10)], 120)).toEqual([])
    expect(g.end([p(2, 60, 10)], 140)).toEqual([{ button: 2, kind: 'click' }])
  })

  it('scrolls on a two-finger drag and never clicks', () => {
    const g = new TouchpadGestures()
    g.start([p(1, 10, 100), p(2, 60, 100)], 0)

    expect(g.move([p(1, 10, 90), p(2, 60, 90)], 50)).toEqual([{ dx: 0, dy: -10, kind: 'scroll' }])
    expect(g.end([p(1, 10, 90), p(2, 60, 90)], 100)).toEqual([])
  })

  it('holds the button for a drag that follows a tap', () => {
    const g = new TouchpadGestures()
    g.start([p(1, 0, 0)], 0)
    expect(g.end([p(1, 0, 0)], 100)).toEqual([{ button: 0, kind: 'click' }])

    g.start([p(1, 0, 0)], 250)
    expect(g.move([p(1, 20, 0)], 400)).toEqual([{ kind: 'press' }, { dx: 20, dy: 0, kind: 'move' }])
    expect(g.move([p(1, 30, 0)], 500)).toEqual([{ dx: 10, dy: 0, kind: 'move' }])
    expect(g.end([p(1, 30, 0)], 600)).toEqual([{ kind: 'release' }])
  })

  it('clicks twice for a double tap', () => {
    const g = new TouchpadGestures()
    g.start([p(1, 0, 0)], 0)
    expect(g.end([p(1, 0, 0)], 80)).toEqual([{ button: 0, kind: 'click' }])
    g.start([p(1, 2, 0)], 200)
    expect(g.end([p(1, 2, 0)], 280)).toEqual([{ button: 0, kind: 'click' }])
  })

  it('ignores a long touch that never moved', () => {
    const g = new TouchpadGestures()
    g.start([p(1, 0, 0)], 0)

    expect(g.end([p(1, 0, 0)], 900)).toEqual([])
  })

  it('right-clicks once for a finger held still, and its lift clicks nothing more', () => {
    const g = new TouchpadGestures()
    g.start([p(1, 0, 0)], 0)
    g.move([p(1, 3, 0)], 200) // a tremble inside the tap slop is still a hold

    expect(g.hold(LONG_PRESS_MS - 1)).toEqual([])
    expect(g.hold(LONG_PRESS_MS)).toEqual([{ button: 2, kind: 'click' }])
    expect(g.hold(LONG_PRESS_MS + 100)).toEqual([])
    expect(g.end([p(1, 3, 0)], 900)).toEqual([])
    // The hold arms no tap-and-drag: the next touch is a fresh one.
    g.start([p(1, 3, 0)], 950)
    expect(g.end([p(1, 3, 0)], 1000)).toEqual([{ button: 0, kind: 'click' }])
  })

  it('holds no right-click for a finger that moved, two fingers or a tap-and-drag', () => {
    const moved = new TouchpadGestures()
    moved.start([p(1, 0, 0)], 0)
    moved.move([p(1, 30, 0)], 100)
    expect(moved.hold(LONG_PRESS_MS)).toEqual([])

    const two = new TouchpadGestures()
    two.start([p(1, 0, 0), p(2, 40, 0)], 0)
    expect(two.hold(LONG_PRESS_MS)).toEqual([])

    const drag = new TouchpadGestures()
    drag.start([p(1, 0, 0)], 0)
    drag.end([p(1, 0, 0)], 80)
    drag.start([p(1, 0, 0)], 200)
    expect(drag.hold(200 + LONG_PRESS_MS)).toEqual([])
  })

  it('lets go of the button when a drag is cancelled', () => {
    const g = new TouchpadGestures()
    g.start([p(1, 0, 0)], 0)
    g.end([p(1, 0, 0)], 100)
    g.start([p(1, 0, 0)], 200)
    g.move([p(1, 30, 0)], 300)

    expect(g.cancel()).toEqual([{ kind: 'release' }])
  })

  it('clicks nothing for a cancelled gesture, even when a finger the cancel left down lifts', () => {
    const g = new TouchpadGestures()
    g.start([p(1, 10, 10), p(2, 60, 10)], 0)

    // A touchcancel may name only some of the touches; the other finger is still down.
    expect(g.cancel()).toEqual([])
    expect(g.move([p(2, 61, 10)], 40)).toEqual([])
    expect(g.hold(LONG_PRESS_MS)).toEqual([])
    expect(g.end([p(2, 61, 10)], 80)).toEqual([])

    // The next touch starts a fresh gesture, which taps as usual.
    g.start([p(1, 0, 0)], 200)
    expect(g.end([p(1, 0, 0)], 260)).toEqual([{ button: 0, kind: 'click' }])
  })
})

type Seen = { buttons: number; type: string; via: string; x: number; y: number }

describe('bindTouchpad', () => {
  const unbinds: Array<() => void> = []

  afterEach(() => {
    unbinds.splice(0).forEach(off => off())
    document.body.innerHTML = ''
    ;(document as Document & { captureElement?: Element | null }).captureElement = null
  })

  function stage() {
    const container = document.createElement('div')
    const canvas = document.createElement('canvas')
    container.append(canvas)
    document.body.append(container)
    canvas.getBoundingClientRect = () =>
      ({ bottom: 244, height: 224, left: 10, right: 410, top: 20, width: 400, x: 10, y: 20 }) as DOMRect
    const seen: Seen[] = []

    for (const type of ['mousedown', 'mousemove', 'mouseup', 'wheel']) {
      canvas.addEventListener(type, event => {
        const e = event as MouseEvent
        seen.push({ buttons: e.buttons, type, via: 'canvas', x: e.clientX, y: e.clientY })
      })
    }

    const gestures = vi.fn()
    canvas.addEventListener('touchstart', gestures)
    canvas.addEventListener('touchend', gestures)
    unbinds.push(bindTouchpad(container, () => canvas))

    return { canvas, container, gestures, seen }
  }

  function touch(target: Element, type: string, points: Array<[number, number, number]>, at: number) {
    const event = new Event(type, { bubbles: true, cancelable: true })
    const changedTouches = points.map(([identifier, clientX, clientY]) => ({ clientX, clientY, identifier }))
    Object.defineProperty(event, 'changedTouches', { value: changedTouches })
    Object.defineProperty(event, 'timeStamp', { value: at })
    target.dispatchEvent(event)

    return event
  }

  it('shows the pointer at the centre; a tap clicks there and never reaches noVNC as a touch', () => {
    const { canvas, gestures, seen } = stage()

    expect(seen).toEqual([{ buttons: 0, type: 'mousemove', via: 'canvas', x: 210, y: 132 }])

    const down = touch(canvas, 'touchstart', [[1, 50, 50]], 1000)
    touch(canvas, 'touchend', [[1, 50, 50]], 1100)

    expect(down.defaultPrevented).toBe(true)
    expect(gestures).not.toHaveBeenCalled()
    expect(seen.slice(1)).toEqual([
      { buttons: 1, type: 'mousedown', via: 'canvas', x: 210, y: 132 },
      { buttons: 0, type: 'mouseup', via: 'canvas', x: 210, y: 132 }
    ])
  })

  it('clicks nothing when the browser cancels one of two fingers and the other then lifts', () => {
    const { canvas, seen } = stage()
    touch(
      canvas,
      'touchstart',
      [
        [1, 50, 50],
        [2, 90, 50]
      ],
      1000
    )
    touch(canvas, 'touchcancel', [[1, 50, 50]], 1040)
    touch(canvas, 'touchend', [[2, 90, 50]], 1080)

    expect(seen.slice(1)).toEqual([])
  })

  it('right-clicks where the pointer is when a finger stays down, with a short buzz', () => {
    vi.useFakeTimers()
    const vibrate = vi.fn()
    Object.defineProperty(navigator, 'vibrate', { configurable: true, value: vibrate })

    try {
      const { canvas, seen } = stage()
      touch(canvas, 'touchstart', [[1, 50, 50]], 1000)
      vi.advanceTimersByTime(LONG_PRESS_MS - 1)
      expect(seen.slice(1)).toEqual([])

      vi.advanceTimersByTime(1)
      touch(canvas, 'touchend', [[1, 50, 50]], 1800)

      expect(seen.slice(1)).toEqual([
        { buttons: 2, type: 'mousedown', via: 'canvas', x: 210, y: 132 },
        { buttons: 0, type: 'mouseup', via: 'canvas', x: 210, y: 132 }
      ])
      expect(vibrate).toHaveBeenCalledOnce()
    } finally {
      vi.useRealTimers()
      Reflect.deleteProperty(navigator, 'vibrate')
    }
  })

  it('never turns a quick tap or a lifted finger into a right-click', () => {
    vi.useFakeTimers()

    try {
      const { canvas, seen } = stage()
      touch(canvas, 'touchstart', [[1, 50, 50]], 1000)
      touch(canvas, 'touchend', [[1, 50, 50]], 1100)
      vi.advanceTimersByTime(2 * LONG_PRESS_MS)

      expect(seen.slice(1).map(e => `${e.type}:${e.buttons}`)).toEqual(['mousedown:1', 'mouseup:0'])
    } finally {
      vi.useRealTimers()
    }
  })

  it("releases the button through window while noVNC's mouse capture is on", () => {
    const { canvas, seen } = stage()
    const doc = document as Document & { captureElement?: Element | null }
    // noVNC 1.7: mousedown sets document.captureElement; only a mouseup on window (its proxy) releases it.
    canvas.addEventListener('mousedown', () => {
      doc.captureElement = canvas
    })
    window.addEventListener(
      'mouseup',
      event => {
        if (doc.captureElement) {
          seen.push({ buttons: (event as MouseEvent).buttons, type: 'mouseup', via: 'window', x: 0, y: 0 })
          doc.captureElement = null
        }
      },
      { once: true }
    )

    touch(canvas, 'touchstart', [[1, 50, 50]], 1000)
    touch(canvas, 'touchend', [[1, 50, 50]], 1100)

    expect(seen.map(s => `${s.type}@${s.via}`)).toEqual(['mousemove@canvas', 'mousedown@canvas', 'mouseup@window'])
    expect(doc.captureElement).toBeNull()
  })

  it('retries a release on the capture proxy if the capture stayed on', () => {
    const { canvas } = stage()
    const doc = document as Document & { captureElement?: Element | null }
    const proxy = document.createElement('div')
    proxy.id = 'noVNC_mouse_capture_elem'
    document.body.append(proxy)
    const proxied = vi.fn(() => {
      doc.captureElement = null
    })
    proxy.addEventListener('mouseup', proxied)
    canvas.addEventListener('mousedown', () => {
      doc.captureElement = canvas
    })

    touch(canvas, 'touchstart', [[1, 50, 50]], 1000)
    touch(canvas, 'touchend', [[1, 50, 50]], 1100)

    expect(proxied).toHaveBeenCalledTimes(1)
    expect(doc.captureElement).toBeNull()
  })

  it('moves the pointer with the finger and keeps it on the screen', () => {
    const { canvas, seen } = stage()
    touch(canvas, 'touchstart', [[1, 50, 50]], 1000)
    touch(canvas, 'touchmove', [[1, 60, 55]], 1100)
    touch(canvas, 'touchmove', [[1, 400, 55]], 2100)

    expect(seen.filter(s => s.type === 'mousemove').map(s => [s.x, s.y])).toEqual([
      [210, 132],
      [220, 137],
      [409, 137]
    ])
  })

  it('scrolls the natural way with two fingers', () => {
    const { canvas, seen } = stage()
    let wheel: WheelEvent | null = null
    canvas.addEventListener('wheel', event => {
      wheel = event as WheelEvent
    })
    touch(
      canvas,
      'touchstart',
      [
        [1, 50, 200],
        [2, 90, 200]
      ],
      1000
    )
    touch(
      canvas,
      'touchmove',
      [
        [1, 50, 180],
        [2, 90, 180]
      ],
      1050
    )

    expect(seen.at(-1)?.type).toBe('wheel')
    expect(wheel!.deltaY).toBeGreaterThan(0)
  })

  it('lets go of a held button and stops listening when unbound', () => {
    const { canvas, container, gestures, seen } = stage()
    touch(canvas, 'touchstart', [[1, 50, 50]], 1000)
    touch(canvas, 'touchend', [[1, 50, 50]], 1100)
    touch(canvas, 'touchstart', [[1, 50, 50]], 1200)
    touch(canvas, 'touchmove', [[1, 80, 50]], 1300)
    expect(seen.at(-2)).toMatchObject({ buttons: 1, type: 'mousedown' })

    unbinds.splice(0).forEach(off => off())
    expect(seen.at(-1)).toMatchObject({ buttons: 0, type: 'mouseup' })

    touch(canvas, 'touchstart', [[1, 50, 50]], 2000)
    expect(gestures).toHaveBeenCalledTimes(1)
    expect(container.isConnected).toBe(true)
  })
})
