import { afterEach, describe, expect, it, vi } from 'vitest'

import { requestScrollFrame, subscribeScrollFrame } from './scroll-frame-scheduler'

const frames = new Map<number, FrameRequestCallback>()
let serial = 0

vi.stubGlobal('requestAnimationFrame', (callback: FrameRequestCallback) => {
  frames.set(++serial, callback)

  return serial
})
vi.stubGlobal('cancelAnimationFrame', (id: number) => frames.delete(id))

afterEach(() => {
  frames.clear()
})

function fakeViewport(scrollTop = 0) {
  const rect = { bottom: 600, height: 600, top: 0 } as DOMRect
  const element = { getBoundingClientRect: () => rect, scrollTop } as unknown as HTMLElement

  return { element, rect }
}

function flush() {
  const pending = [...frames.values()]
  frames.clear()
  pending.forEach(callback => callback(0))
}

describe('scroll frame scheduler', () => {
  it('coalesces a burst into one frame and measures the viewport once', () => {
    const { element, rect } = fakeViewport()
    const read = vi.fn()
    const unsubscribe = subscribeScrollFrame(element, { read })

    requestScrollFrame(element)
    requestScrollFrame(element)
    requestScrollFrame(element)
    expect(frames.size).toBe(1)

    flush()
    expect(read).toHaveBeenCalledTimes(1)
    const geometry = read.mock.calls[0][0]
    expect(geometry.rect).toBe(rect)
    expect(geometry.scrollTop).toBe(0)
    expect(geometry.readRect(element)).toBe(rect)

    unsubscribe()
  })

  it('runs every read before the first write, whatever the subscription order', () => {
    const { element } = fakeViewport()
    const order: string[] = []
    const unsubscribeLate = subscribeScrollFrame(element, {
      read: () => order.push('late read'),
      write: () => order.push('late write')
    })
    const unsubscribeEarly = subscribeScrollFrame(element, {
      read: () => order.push('early read'),
      write: () => order.push('early write')
    })

    requestScrollFrame(element)
    flush()

    expect(order).toEqual(['late read', 'early read', 'late write', 'early write'])

    unsubscribeLate()
    unsubscribeEarly()
  })

  it('keeps one frame per viewport and cancels a pending one when the last subscriber leaves', () => {
    const first = fakeViewport()
    const second = fakeViewport()
    const unsubscribeFirst = subscribeScrollFrame(first.element, { read: vi.fn() })
    const unsubscribeSecond = subscribeScrollFrame(second.element, { read: vi.fn() })

    requestScrollFrame(first.element)
    requestScrollFrame(second.element)
    expect(frames.size).toBe(2)

    unsubscribeFirst()
    unsubscribeSecond()
    expect(frames.size).toBe(0)

    // A request for a viewport nobody watches is a no-op, never a leaked frame.
    requestScrollFrame(first.element)
    expect(frames.size).toBe(0)
  })

  it('lets a write queue the next frame once the current one has started', () => {
    const { element } = fakeViewport()
    const read = vi.fn()
    const unsubscribe = subscribeScrollFrame(element, {
      read,
      write: () => requestScrollFrame(element)
    })

    requestScrollFrame(element)
    flush()
    expect(frames.size).toBe(1)

    flush()
    expect(read).toHaveBeenCalledTimes(2)
    unsubscribe()
  })
})
