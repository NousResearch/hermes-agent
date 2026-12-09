import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import type { ReactNode } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { TimelineRail } from './timeline-rail'

vi.mock('@/components/ui/tooltip', () => ({ Tip: ({ children }: { children: ReactNode }) => children }))

let roCallbacks: Array<(entries: Array<{ contentRect: { height: number; width: number } }>) => void> = []

beforeEach(() => {
  roCallbacks = []

  class FakeResizeObserver {
    constructor(cb: (entries: Array<{ contentRect: { height: number; width: number } }>) => void) {
      roCallbacks.push(cb)
    }

    observe() {}
    unobserve() {}
    disconnect() {}
  }

  vi.stubGlobal('ResizeObserver', FakeResizeObserver)
  vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockReturnValue({
    width: 48,
    height: 300,
    top: 0,
    left: 0,
    bottom: 300,
    right: 48,
    x: 0,
    y: 0,
    toJSON: () => ({})
  })
  vi.spyOn(HTMLElement.prototype, 'clientHeight', 'get').mockReturnValue(300)
  vi.spyOn(HTMLElement.prototype, 'clientWidth', 'get').mockReturnValue(48)
  vi.spyOn(HTMLElement.prototype, 'offsetHeight', 'get').mockReturnValue(300)
  vi.spyOn(HTMLElement.prototype, 'offsetWidth', 'get').mockReturnValue(48)
  HTMLElement.prototype.scrollTo = vi.fn()
})

afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
  globalThis.document.documentElement.style.fontSize = ''
})

const entries = Array.from({ length: 5000 }, (_, index) => ({ id: `message-${index}`, preview: `Message ${index}` }))

describe('TimelineRail', () => {
  it('bounds mounted buttons for thousands of prompts', () => {
    const view = render(<TimelineRail activeIndex={0} entries={entries} loadingId={null} onJump={vi.fn()} />)

    expect(view.container.querySelectorAll('button').length).toBeGreaterThan(0)
    expect(view.container.querySelectorAll('button').length).toBeLessThan(60)
  })

  it('keeps the active bar compact without hover and routes selection by stable ID', () => {
    const onJump = vi.fn()
    render(<TimelineRail activeIndex={0} entries={entries} loadingId={null} onJump={onJump} />)

    const active = screen.getByRole('button', { name: 'Message 0' })

    expect(active.getAttribute('aria-current')).toBe('location')
    fireEvent.click(active)
    expect(onJump).toHaveBeenCalledWith('message-0')
  })

  it('scrolls the active tick into view on a cached-pitch remount after the first resize', async () => {
    vi.resetModules()
    globalThis.document.documentElement.style.fontSize = '16px'
    const { TimelineRail: FreshRail } = await import('./timeline-rail')
    const first = render(
      <FreshRail activeIndex={0} entries={entries.slice(0, 500)} loadingId={null} onJump={vi.fn()} />
    )

    act(() => {
      for (const cb of roCallbacks) {
        cb([{ contentRect: { height: 200, width: 48 } }])
      }
    })
    first.unmount()
    roCallbacks = []
    vi.spyOn(HTMLElement.prototype, 'clientHeight', 'get').mockReturnValue(0)

    const { container } = render(
      <FreshRail activeIndex={400} entries={entries.slice(0, 500)} loadingId={null} onJump={vi.fn()} />
    )
    const scroller = container.querySelector<HTMLElement>('[data-slot="thread-timeline-ticks"]')!

    act(() => {
      for (const cb of roCallbacks) {
        cb([{ contentRect: { height: 200, width: 48 } }])
      }
    })

    expect(scroller.scrollTop).toBe(2607)
  })

  it('recomputes tick pitch on root font-size changes even when rail height stays clamped at 50%', async () => {
    vi.resetModules()
    globalThis.document.documentElement.style.fontSize = '16px'
    const { TimelineRail: FreshRail } = await import('./timeline-rail')
    const { container } = render(
      <FreshRail activeIndex={0} entries={entries.slice(0, 500)} loadingId={null} onJump={vi.fn()} />
    )

    const track = container.querySelector<HTMLElement>('.thread-timeline-track')!
    expect(track.style.height).toBe(`${500 * 7}px`)

    globalThis.document.documentElement.style.fontSize = '24px'

    act(() => {
      for (const cb of roCallbacks) {
        cb([{ contentRect: { height: 300, width: 72 } }])
      }
    })

    expect(track.style.height).toBe(`${500 * 10.5}px`)
  })

  it('expands hovered bars on pointermove even when CSS :hover does not match', async () => {
    vi.resetModules()
    globalThis.document.documentElement.style.fontSize = '16px'
    const rafs: FrameRequestCallback[] = []
    vi.spyOn(window, 'requestAnimationFrame').mockImplementation(cb => {
      rafs.push(cb)

      return rafs.length
    })
    const { TimelineRail: FreshRail } = await import('./timeline-rail')
    const { container } = render(
      <FreshRail activeIndex={0} entries={entries.slice(0, 500)} loadingId={null} onJump={vi.fn()} />
    )

    const scroller = container.querySelector<HTMLElement>('[data-slot="thread-timeline-ticks"]')!
    fireEvent.pointerMove(scroller, { clientY: 21 })

    act(() => {
      while (rafs.length > 0) {
        rafs.shift()!(16)
      }
    })

    const bars = [...container.querySelectorAll<HTMLElement>('[data-slot="timeline-bar"]')]
    expect(bars.some(bar => bar.style.width !== '0.5rem')).toBe(true)
  })
})
