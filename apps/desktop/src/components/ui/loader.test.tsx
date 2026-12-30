import { act, cleanup, render } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { PaneVisibleContext } from '@/components/pane-shell/pane-visibility'

import { Loader } from './loader'

const tree = (visible: boolean) => (
  <PaneVisibleContext.Provider value={visible}>
    <Loader />
  </PaneVisibleContext.Provider>
)

describe('Loader frame loop', () => {
  let frames: Map<number, FrameRequestCallback>
  let nextId = 0

  // Runs the queued frame, if any. The loop owes a new one only while its tab is on screen.
  const flush = (now: number) =>
    act(() => {
      const queued = [...frames.values()]
      frames.clear()
      queued.forEach(callback => callback(now))
    })

  beforeEach(() => {
    frames = new Map()
    vi.stubGlobal('requestAnimationFrame', (callback: FrameRequestCallback) => {
      nextId += 1
      frames.set(nextId, callback)

      return nextId
    })
    vi.stubGlobal('cancelAnimationFrame', (id: number) => frames.delete(id))
  })

  afterEach(() => {
    cleanup()
    vi.unstubAllGlobals()
  })

  it('stops while its tab is hidden and runs again when the tab returns', () => {
    const { container, rerender } = render(tree(true))
    flush(100)
    expect(frames.size).toBe(1)

    rerender(tree(false))
    flush(200)
    expect(frames.size).toBe(0)
    // Still drawn, so returning to the tab never flashes an empty spinner.
    expect(container.querySelector('path')?.getAttribute('d')).toBeTruthy()

    rerender(tree(true))
    flush(300)
    expect(frames.size).toBe(1)
  })
})
