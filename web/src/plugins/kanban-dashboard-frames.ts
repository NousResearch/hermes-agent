/**
 * Simulated animation frames for the kanban plugin tests.
 *
 * `requestAnimationFrame` only queues its callback; `nextFrame()` runs the callbacks queued before it,
 * once, as one display refresh would. No wall clock is read, so the frame is deterministic.
 * Callbacks queued while a frame runs wait for the following frame, as in a browser.
 */
import { act } from 'react'
import { afterEach, beforeEach, vi } from 'vitest'

export function installFrameClock(): () => void {
  let queue: { id: number; callback: FrameRequestCallback }[] = []
  let lastId = 0

  beforeEach(() => {
    queue = []
    vi.stubGlobal('requestAnimationFrame', (callback: FrameRequestCallback) => {
      lastId += 1
      queue.push({ id: lastId, callback })
      return lastId
    })
    vi.stubGlobal('cancelAnimationFrame', (id: number) => {
      queue = queue.filter(frame => frame.id !== id)
    })
  })

  afterEach(() => {
    queue = []
  })

  return () => {
    act(() => {
      const due = queue
      queue = []
      for (const frame of due) frame.callback(0)
    })
  }
}
