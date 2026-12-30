// @vitest-environment jsdom
import { cleanup, render } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { PaneVisibleContext } from '@/components/pane-shell/pane-visibility'
import { __resetActivityClockForTests } from '@/lib/shared-activity-clock'

import { PortalStatusGlyph } from './portal-status-glyph'

interface MockAnim {
  cancel: ReturnType<typeof vi.fn>
  el: HTMLElement
  keyframes: Keyframe[]
  options: KeyframeAnimationOptions
  startTime: unknown
}

function installAnimateMock() {
  const created: MockAnim[] = []
  const origAnimate = window.HTMLElement.prototype.animate
  const origTimeline = Object.getOwnPropertyDescriptor(window.document, 'timeline')
  Object.defineProperty(window.document, 'timeline', { configurable: true, value: { currentTime: 1_000 } })
  window.HTMLElement.prototype.animate = vi.fn(function (this: HTMLElement, keyframes, options) {
    const rec: MockAnim = {
      cancel: vi.fn(),
      el: this,
      keyframes: keyframes as Keyframe[],
      options: options as KeyframeAnimationOptions,
      startTime: null
    }
    created.push(rec)

    return rec as unknown as Animation
  })

  return {
    created,
    restore: () => {
      window.HTMLElement.prototype.animate = origAnimate
      if (origTimeline) {
        Object.defineProperty(window.document, 'timeline', origTimeline)
      } else {
        delete (window.document as unknown as { timeline?: unknown }).timeline
      }
    }
  }
}

describe('PortalStatusGlyph', () => {
  let animMock: ReturnType<typeof installAnimateMock>

  beforeEach(() => {
    vi.useFakeTimers()
    __resetActivityClockForTests()
    animMock = installAnimateMock()
  })

  afterEach(() => {
    cleanup()
    __resetActivityClockForTests()
    animMock.restore()
    vi.useRealTimers()
    vi.restoreAllMocks()
  })

  it('wraps live glyphs in a compositor span with exact stepped WAAPI cadence, zero timers, and stops in hidden panes', () => {
    const { container, rerender } = render(
      <>
        <PortalStatusGlyph state="working" />
        <PortalStatusGlyph state="stalled" />
        <PortalStatusGlyph state="delegating" />
      </>
    )

    expect(vi.getTimerCount()).toBe(0)
    const layers = Array.from(container.querySelectorAll<HTMLElement>('span.portal-indicator-layer'))

    expect(layers).toHaveLength(3)
    expect(layers[0]?.dataset.glyph).toBe('spinner')
    expect(layers[0]?.dataset.animating).toBe('true')
    expect(layers[0]?.querySelector('svg.portal-indicator-svg')).not.toBeNull()
    expect(layers[2]?.dataset.glyph).toBe('orbit')

    expect(animMock.created).toHaveLength(3)
    expect(animMock.created[0]?.el).toBe(layers[0])
    expect(animMock.created[0]?.options).toEqual({
      duration: 1_200,
      easing: 'steps(29)',
      iterations: Number.POSITIVE_INFINITY
    })
    expect(animMock.created[0]?.startTime).toBe(0)
    expect(animMock.created[1]?.startTime).toBe(0)
    expect(animMock.created[2]?.options).toEqual({
      duration: 2_200,
      easing: 'steps(53)',
      iterations: Number.POSITIVE_INFINITY
    })
    expect(animMock.created[2]?.startTime).toBe(0)

    rerender(
      <PaneVisibleContext.Provider value={false}>
        <PortalStatusGlyph state="working" />
        <PortalStatusGlyph state="delegating" />
      </PaneVisibleContext.Provider>
    )

    expect(vi.getTimerCount()).toBe(0)
    expect(container.querySelector('[data-animating="true"]')).toBeNull()
    for (const rec of animMock.created) {
      expect(rec.cancel).toHaveBeenCalledTimes(1)
    }
  })

  it('schedules zero animations and timers for static and idle states', () => {
    render(
      <>
        <PortalStatusGlyph state="done" />
        <PortalStatusGlyph state="failed" />
        <PortalStatusGlyph state="needs-input" />
        <PortalStatusGlyph state="unread" />
        <PortalStatusGlyph state="idle" />
      </>
    )

    expect(vi.getTimerCount()).toBe(0)
    expect(animMock.created).toHaveLength(0)
  })
})
