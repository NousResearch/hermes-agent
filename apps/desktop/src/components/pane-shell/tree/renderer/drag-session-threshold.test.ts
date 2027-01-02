// @vitest-environment jsdom
import type { PointerEvent as ReactPointerEvent } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { startDragSession } from './drag-session'

let frames: FrameRequestCallback[] = []

function flushFrames() {
  const queued = frames
  frames = []
  queued.forEach(frame => frame(0))
}

function dragHandle(): HTMLElement {
  const handle = document.createElement('div')
  handle.setPointerCapture = vi.fn()
  handle.hasPointerCapture = vi.fn(() => false)
  handle.releasePointerCapture = vi.fn()
  document.body.append(handle)

  return handle
}

function pointerDown(handle: HTMLElement, x: number, y: number): ReactPointerEvent<HTMLElement> {
  return {
    button: 0,
    clientX: x,
    clientY: y,
    currentTarget: handle,
    pointerId: 1
  } as unknown as ReactPointerEvent<HTMLElement>
}

function pointerMove(x: number, y: number) {
  window.dispatchEvent(new MouseEvent('pointermove', { clientX: x, clientY: y }))
}

function pointerUp() {
  window.dispatchEvent(new MouseEvent('pointerup'))
}

describe('startDragSession threshold (HADESK-1016)', () => {
  beforeEach(() => {
    frames = []
    vi.stubGlobal('requestAnimationFrame', (frame: FrameRequestCallback) => frames.push(frame))
    vi.stubGlobal('cancelAnimationFrame', () => {
      frames = []
    })
  })

  afterEach(() => {
    vi.unstubAllGlobals()
    document.body.innerHTML = ''
  })

  it('keeps a 6–7 px pointer jitter a tap instead of engaging a drag', () => {
    const spec = { onCommit: vi.fn(), onEngage: vi.fn(), onTap: vi.fn(), resolveMove: vi.fn(() => null) }

    startDragSession(pointerDown(dragHandle(), 100, 100), spec)
    pointerMove(106, 100)
    flushFrames()
    pointerMove(107, 101)
    flushFrames()

    expect(spec.onEngage).not.toHaveBeenCalled()
    expect(spec.resolveMove).not.toHaveBeenCalled()

    pointerUp()

    expect(spec.onTap).toHaveBeenCalledTimes(1)
    expect(spec.onCommit).not.toHaveBeenCalled()
  })

  it('engages the drag once the pointer travels 9 px', () => {
    const spec = { onCommit: vi.fn(), onEngage: vi.fn(), onTap: vi.fn(), resolveMove: vi.fn(() => null) }

    startDragSession(pointerDown(dragHandle(), 100, 100), spec)
    pointerMove(104, 100)
    flushFrames()
    expect(spec.onEngage).not.toHaveBeenCalled()

    pointerMove(109, 100)
    flushFrames()

    expect(spec.onEngage).toHaveBeenCalledTimes(1)
    expect(spec.onEngage).toHaveBeenCalledWith(109, 100)

    pointerUp()

    expect(spec.onCommit).toHaveBeenCalledTimes(1)
    expect(spec.onTap).not.toHaveBeenCalled()
  })
})
