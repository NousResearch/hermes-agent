// @vitest-environment jsdom
import { act, render } from '@testing-library/react'
import { useRef } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { TRANSCRIPT_WINDOW_MIN_ROWS, TranscriptWindowRows } from './window-rows'

const ROW_HEIGHT = 600
const VIEWPORT_HEIGHT = 300

function Harness({ count, scrollTop, viewportHeight = VIEWPORT_HEIGHT }: { count: number; scrollTop: number; viewportHeight?: number }) {
  const scrollRef = useRef<HTMLDivElement | null>(null)

  const setRef = (node: HTMLDivElement | null) => {
    scrollRef.current = node

    if (node) {
      Object.defineProperty(node, 'clientHeight', { configurable: true, value: viewportHeight })
      node.scrollTop = scrollTop
    }
  }

  const rows = Array.from({ length: count }, (_, index) => (
    <div data-row-key={`row-${index}`} key={`row-${index}`}>
      row {index}
    </div>
  ))

  return (
    <div data-testid="viewport" ref={setRef}>
      <TranscriptWindowRows rows={rows} scrollRef={scrollRef} sessionKey="session" />
    </div>
  )
}

const mountedKeys = (container: HTMLElement) =>
  [...container.querySelectorAll<HTMLElement>('[data-row-key]')].map(node => node.dataset.rowKey)

beforeEach(() => {
  vi.stubGlobal(
    'ResizeObserver',
    class {
      observe() {}
      unobserve() {}
      disconnect() {}
    }
  )
  vi.stubGlobal('requestAnimationFrame', (callback: FrameRequestCallback) => {
    callback(0)

    return 1
  })
  vi.stubGlobal('cancelAnimationFrame', () => {})
  vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockImplementation(function (this: HTMLElement) {
    return new DOMRect(0, 0, 100, this.dataset.rowKey ? ROW_HEIGHT : 0)
  })
})

afterEach(() => {
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
})

describe('TranscriptWindowRows', () => {
  it('mounts only the rows around the viewport and reserves the bands with placeholders', async () => {
    const { container } = render(<Harness count={12} scrollTop={3600} />)
    await act(async () => {})

    expect(mountedKeys(container)).toEqual(['row-4', 'row-5', 'row-6', 'row-7'])

    const head = container.querySelector<HTMLElement>('[data-transcript-placeholder="head:4"]')
    const tail = container.querySelector<HTMLElement>('[data-transcript-placeholder="tail:8"]')
    expect(head?.style.height).toBe('2400px')
    expect(tail?.style.height).toBe('2400px')
  })

  it('leaves a short transcript fully mounted', async () => {
    const { container } = render(<Harness count={TRANSCRIPT_WINDOW_MIN_ROWS} scrollTop={3600} />)
    await act(async () => {})

    expect(mountedKeys(container)).toEqual(Array.from({ length: TRANSCRIPT_WINDOW_MIN_ROWS }, (_, index) => `row-${index}`))
    expect(container.querySelector('[data-transcript-placeholder]')).toBeNull()
  })

  it('stays inert when the viewport has no layout height', async () => {
    const { container } = render(<Harness count={12} scrollTop={3600} viewportHeight={0} />)
    await act(async () => {})

    expect(mountedKeys(container)).toEqual(Array.from({ length: 12 }, (_, index) => `row-${index}`))
    expect(container.querySelector('[data-transcript-placeholder]')).toBeNull()
  })
})
