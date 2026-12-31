import { act, render } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { RESPONSE_REVEAL_LINE_DELAY_MS, RESPONSE_REVEAL_LINE_DURATION_MS, ResponseLineReveal } from './response-reveal'

function mockLineGeometry(container: HTMLElement, rects: { bottom: number; top: number }[], width = 480) {
  const host = container.firstElementChild as HTMLElement
  const content = host.firstElementChild as HTMLElement

  vi.spyOn(content, 'getBoundingClientRect').mockReturnValue({
    bottom: 60,
    height: 60,
    left: 0,
    right: width,
    toJSON: () => ({}),
    top: 0,
    width,
    x: 0,
    y: 0
  } as DOMRect)

  const origCreateRange = host.ownerDocument.createRange.bind(host.ownerDocument)

  vi.spyOn(host.ownerDocument, 'createRange').mockImplementation(() => {
    const range = origCreateRange()

    range.getClientRects = () =>
      rects.map(
        r =>
          ({
            bottom: r.bottom,
            height: r.bottom - r.top,
            left: 0,
            right: width,
            toJSON: () => ({}),
            top: r.top,
            width,
            x: 0,
            y: r.top
          }) as DOMRect
      ) as unknown as DOMRectList

    return range
  })
}

describe('ResponseLineReveal', () => {
  afterEach(() => {
    vi.restoreAllMocks()
    vi.useRealTimers()
  })

  it('reveals measured visual lines with 120ms stagger, reserves final height, and clears after completion', () => {
    vi.useFakeTimers()

    const { container, rerender } = render(
      <ResponseLineReveal enabled={false}>
        <p>Line one and line two and line three.</p>
      </ResponseLineReveal>
    )

    mockLineGeometry(container, [
      { bottom: 20, top: 0 },
      { bottom: 40, top: 20 },
      { bottom: 60, top: 40 }
    ])

    rerender(
      <ResponseLineReveal enabled>
        <p>Line one and line two and line three.</p>
      </ResponseLineReveal>
    )

    const host = container.querySelector<HTMLElement>('[data-response-reveal="active"]')
    const lines = [...container.querySelectorAll<HTMLElement>('[data-response-reveal-line]')]
    const inners = [...container.querySelectorAll<HTMLElement>('.response-reveal__slice-inner')]

    expect(host).not.toBeNull()
    expect(host?.style.minHeight).toBe('60px')
    expect(lines).toHaveLength(3)
    expect(inners.map(el => el.style.getPropertyValue('--response-line-delay'))).toEqual([
      '0ms',
      `${RESPONSE_REVEAL_LINE_DELAY_MS}ms`,
      `${RESPONSE_REVEAL_LINE_DELAY_MS * 2}ms`
    ])
    expect(container.querySelector('.response-reveal__slices')?.getAttribute('aria-hidden')).toBe('true')

    act(() => {
      vi.advanceTimersByTime(RESPONSE_REVEAL_LINE_DELAY_MS * 2 + RESPONSE_REVEAL_LINE_DURATION_MS + 50)
    })

    expect(container.querySelector('[data-response-reveal="active"]')).toBeNull()
  })

  it('skips staggering immediately when instant or prefers-reduced-motion is enabled', () => {
    const { container } = render(
      <ResponseLineReveal enabled instant>
        <p>Reduced motion response.</p>
      </ResponseLineReveal>
    )

    expect(container.querySelector('[data-response-reveal="active"]')).toBeNull()
    expect(container.textContent).toContain('Reduced motion response.')
  })

  it('cancels the reveal immediately if container width changes mid-reveal', () => {
    let resizeCallback: ResizeObserverCallback | null = null

    class StubResizeObserver {
      constructor(cb: ResizeObserverCallback) {
        resizeCallback = cb
      }
      disconnect() {}
      observe() {}
      unobserve() {}
    }

    vi.stubGlobal('ResizeObserver', StubResizeObserver)

    const { container, rerender } = render(
      <ResponseLineReveal enabled={false}>
        <p>Resize test response.</p>
      </ResponseLineReveal>
    )

    mockLineGeometry(
      container,
      [
        { bottom: 20, top: 0 },
        { bottom: 40, top: 20 }
      ],
      480
    )

    rerender(
      <ResponseLineReveal enabled>
        <p>Resize test response.</p>
      </ResponseLineReveal>
    )

    expect(container.querySelector('[data-response-reveal="active"]')).not.toBeNull()

    act(() => {
      resizeCallback?.([{ contentRect: { width: 320 } } as unknown as ResizeObserverEntry], {} as ResizeObserver)
    })

    expect(container.querySelector('[data-response-reveal="active"]')).toBeNull()
    vi.unstubAllGlobals()
  })
})
