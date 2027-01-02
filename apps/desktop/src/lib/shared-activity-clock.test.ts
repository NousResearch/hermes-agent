// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { RENDERER_ANIMATIONS_PAUSED_ATTRIBUTE } from '@/lib/renderer-loop-pause'
import { installWindowStateBridge, setDocumentHidden, type WindowStateBridge } from '@/test/window-state'

import { __resetActivityClockForTests, subscribeCompositorStepAnimation } from './shared-activity-clock'

function installIntersectionObserver() {
  let callback: IntersectionObserverCallback | null = null
  const observed = new Set<Element>()

  class MockIO {
    constructor(cb: IntersectionObserverCallback) {
      callback = cb
    }
    disconnect() {
      observed.clear()
    }
    observe(el: Element) {
      observed.add(el)
    }
    unobserve(el: Element) {
      observed.delete(el)
    }
  }

  vi.stubGlobal('IntersectionObserver', MockIO)

  return {
    emit: (target: Element, isIntersecting: boolean) => {
      callback?.([{ isIntersecting, target } as IntersectionObserverEntry], {} as IntersectionObserver)
    },
    observed
  }
}

function installAnimateMock() {
  const created: Array<{
    cancel: ReturnType<typeof vi.fn>
    keyframes: Keyframe[]
    options: KeyframeAnimationOptions
    startTime: unknown
  }> = []
  const origAnimate = window.HTMLElement.prototype.animate
  const origTimeline = Object.getOwnPropertyDescriptor(window.document, 'timeline')
  Object.defineProperty(window.document, 'timeline', { configurable: true, value: { currentTime: 420 } })
  window.HTMLElement.prototype.animate = vi.fn(function (this: HTMLElement, keyframes, options) {
    const rec = {
      cancel: vi.fn(),
      keyframes: keyframes as Keyframe[],
      options: options as KeyframeAnimationOptions,
      startTime: null as unknown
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

let windowState: WindowStateBridge

describe('subscribeCompositorStepAnimation', () => {
  beforeEach(() => {
    vi.useFakeTimers()
    setDocumentHidden(false)
    vi.spyOn(window.document, 'hasFocus').mockReturnValue(true)
    window.document.documentElement.removeAttribute(RENDERER_ANIMATIONS_PAUSED_ATTRIBUTE)
    windowState = installWindowStateBridge()
    __resetActivityClockForTests()
  })

  afterEach(() => {
    __resetActivityClockForTests()
    setDocumentHidden(false)
    window.document.documentElement.removeAttribute(RENDERER_ANIMATIONS_PAUSED_ATTRIBUTE)
    delete (window as unknown as { hermesDesktop?: unknown }).hermesDesktop
    vi.useRealTimers()
    vi.unstubAllGlobals()
    vi.restoreAllMocks()
  })

  it('runs with zero timers, synced startTime, stays smooth on blur, and pauses when off-screen, hidden, or paused', async () => {
    const io = installIntersectionObserver()
    const animMock = installAnimateMock()

    try {
      const el = window.document.createElement('span')
      const unsub = subscribeCompositorStepAnimation({
        durationMs: 1_200,
        keyframes: [{ transform: 'rotate(0deg)' }, { transform: 'rotate(360deg)' }],
        steps: 29,
        target: el
      })

      expect(vi.getTimerCount()).toBe(0)
      expect(io.observed.has(el)).toBe(true)
      expect(animMock.created).toHaveLength(1)
      expect(animMock.created[0]?.options).toEqual({
        duration: 1_200,
        easing: 'steps(29)',
        iterations: Number.POSITIVE_INFINITY
      })
      expect(animMock.created[0]?.startTime).toBe(0)
      expect(el.dataset.animating).toBe('true')

      // Blur keeps the compositor animation smooth by default.
      window.dispatchEvent(new Event('blur'))
      vi.advanceTimersByTime(60_000)
      expect(animMock.created[0]?.cancel).not.toHaveBeenCalled()
      expect(el.dataset.animating).toBe('true')

      // Off-screen cancels the animation and drops data-animating.
      io.emit(el, false)
      expect(animMock.created[0]?.cancel).toHaveBeenCalledTimes(1)
      expect(el.dataset.animating).toBeUndefined()

      // Back on-screen restarts in phase with startTime = 0.
      io.emit(el, true)
      expect(animMock.created).toHaveLength(2)
      expect(animMock.created[1]?.startTime).toBe(0)

      // Hidden/minimized window cancels, restoring resumes.
      windowState.emit({ isMinimized: true, isVisible: false })
      expect(animMock.created[1]?.cancel).toHaveBeenCalledTimes(1)
      windowState.emit({ isMinimized: false, isVisible: true })
      expect(animMock.created).toHaveLength(3)

      // Global pause attribute cancels, removing resumes.
      window.document.documentElement.setAttribute(RENDERER_ANIMATIONS_PAUSED_ATTRIBUTE, '')
      await Promise.resolve()
      expect(animMock.created[2]?.cancel).toHaveBeenCalledTimes(1)
      window.document.documentElement.removeAttribute(RENDERER_ANIMATIONS_PAUSED_ATTRIBUTE)
      await Promise.resolve()
      expect(animMock.created).toHaveLength(4)

      unsub()
      expect(animMock.created[3]?.cancel).toHaveBeenCalledTimes(1)
      expect(el.dataset.animating).toBeUndefined()
      expect(vi.getTimerCount()).toBe(0)
    } finally {
      animMock.restore()
    }
  })

  it('pauses when prefers-reduced-motion matches and resumes when cleared', () => {
    const listeners: Array<() => void> = []
    const mql = {
      addEventListener: vi.fn((_ev: string, cb: () => void) => {
        listeners.push(cb)
      }),
      matches: true,
      removeEventListener: vi.fn()
    }
    vi.stubGlobal(
      'matchMedia',
      vi.fn(() => mql)
    )
    const animMock = installAnimateMock()

    try {
      const el = window.document.createElement('span')
      const unsub = subscribeCompositorStepAnimation({
        durationMs: 800,
        keyframes: [{ transform: 'translateY(0)' }, { transform: 'translateY(-15em)' }],
        steps: 10,
        target: el
      })

      expect(animMock.created).toHaveLength(0)
      expect(el.dataset.animating).toBeUndefined()

      mql.matches = false
      for (const cb of listeners) {
        cb()
      }
      expect(animMock.created).toHaveLength(1)
      expect(el.dataset.animating).toBe('true')

      mql.matches = true
      for (const cb of listeners) {
        cb()
      }
      expect(animMock.created[0]?.cancel).toHaveBeenCalledTimes(1)
      expect(el.dataset.animating).toBeUndefined()

      unsub()
    } finally {
      animMock.restore()
    }
  })
})
