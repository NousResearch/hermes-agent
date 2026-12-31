// GlyphSpinner animates on the compositor: every frame is in the DOM from
// mount and a transform keyframes animation scrolls between them. It has no
// timer and performs no per-frame DOM write, because the setInterval +
// `glyph.textContent` ticker this replaced was scheduling a document-scale
// style recalculation on every tick.
//
// These tests therefore pin the DATA and WIRING that make the CSS correct,
// which is all jsdom can see — it has no animation engine, so the motion
// itself is not observable here:
//
//  - the strip carries every frame, in order, so `steps(N)` lands on each one;
//  - the Web Animation feeding `steps()` / duration matches the source data
//    and leaves no unused timing CSS custom properties on the strip, so cadence
//    per variant is verified directly on the animation itself;
//  - no timer is ever created (the ticker is really gone);
//  - the kept-alive-tab gate still resolves to a paused animation.
//
// The CSS itself is verified where it can actually run: e2e/glyph-spinner.spec.ts
// reads getComputedStyle / getAnimations in a real browser. Asserting on the
// text of the stylesheet from here would test the shape of the source rather
// than its behaviour (banned outright — see AGENTS.md), and did in fact break
// on a pure var()-fallback edit that changed no rendered pixel.
import { render, screen } from '@testing-library/react'
import { Profiler, type ProfilerOnRenderCallback } from 'react'
import spinners from 'unicode-animations'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { PaneVisibleContext, SplitVisibleContext } from '@/components/pane-shell/pane-visibility'
import { __resetActivityClockForTests } from '@/lib/shared-activity-clock'

import { GLYPH_SPINNER_FRAME_HEIGHT, GlyphSpinner } from './glyph-spinner'

const BRAILLE = spinners.braille

function strip(): HTMLElement {
  const status = screen.getByRole('status', { name: 'Loading' })
  const found = status.querySelector<HTMLElement>('.glyph-spinner__strip')

  if (!found) {
    throw new Error('no frame strip rendered')
  }

  return found
}

describe('GlyphSpinner', () => {
  it('can be decorative beside visible loading text while standalone loaders keep a status', () => {
    const { container, rerender } = render(<GlyphSpinner decorative />)
    expect(screen.queryByRole('status')).toBeNull()
    expect(container.querySelector('.glyph-spinner')?.parentElement?.getAttribute('aria-hidden')).toBe('true')

    rerender(<GlyphSpinner />)
    expect(screen.getByRole('status', { name: 'Loading' })).toBeTruthy()

    rerender(<GlyphSpinner ariaLabel="Connecting" />)
    expect(screen.getByRole('status', { name: 'Connecting' })).toBeTruthy()
  })

  beforeEach(() => {
    vi.useFakeTimers()
    vi.setSystemTime(new Date('2026-01-01T00:00:00.000Z'))
    vi.spyOn(window.document, 'hasFocus').mockReturnValue(true)
    __resetActivityClockForTests()
  })

  afterEach(() => {
    __resetActivityClockForTests()
    vi.clearAllTimers()
    vi.restoreAllMocks()
    vi.useRealTimers()
  })

  it('renders every frame in source order as the scroll strip', () => {
    render(<GlyphSpinner spinner="braille" />)

    const frames = [...strip().querySelectorAll('.glyph-spinner__frame')].map(node => node.textContent)

    expect(frames).toEqual([...BRAILLE.frames])
  })

  it('feeds steps() and the duration directly to the Web Animation without dead CSS custom properties', () => {
    const animateSpy = vi.fn(() => ({ cancel: vi.fn(), startTime: null }) as unknown as Animation)
    const origAnimate = window.HTMLElement.prototype.animate
    window.HTMLElement.prototype.animate = animateSpy

    try {
      const { rerender } = render(<GlyphSpinner spinner="braille" />)

      // One full cycle is frames x interval; steps(frames) parks on each frame
      // for exactly `interval` ms, which is what the setInterval did.
      expect(animateSpy).toHaveBeenLastCalledWith(
        [{ transform: 'translateY(0)' }, { transform: `translateY(${-1.5 * BRAILLE.frames.length}em)` }],
        {
          duration: BRAILLE.frames.length * BRAILLE.interval,
          easing: `steps(${BRAILLE.frames.length})`,
          iterations: Number.POSITIVE_INFINITY
        }
      )
      expect(strip().style.getPropertyValue('--glyph-spinner-frames')).toBe('')
      expect(strip().style.getPropertyValue('--glyph-spinner-duration')).toBe('')

      const orbit = spinners.orbit
      rerender(<GlyphSpinner spinner="orbit" />)
      expect(animateSpy).toHaveBeenLastCalledWith(
        [{ transform: 'translateY(0)' }, { transform: `translateY(${-1.5 * orbit.frames.length}em)` }],
        {
          duration: orbit.frames.length * orbit.interval,
          easing: `steps(${orbit.frames.length})`,
          iterations: Number.POSITIVE_INFINITY
        }
      )
    } finally {
      window.HTMLElement.prototype.animate = origAnimate
    }
  })

  it('drives strips with synced compositor WAAPI at exact cadence, zero timers, and zero update-phase React commits', () => {
    const created: Array<{
      cancel: ReturnType<typeof vi.fn>
      keyframes: Keyframe[]
      options: KeyframeAnimationOptions
      startTime: unknown
    }> = []
    const origAnimate = window.HTMLElement.prototype.animate
    const origTimeline = Object.getOwnPropertyDescriptor(window.document, 'timeline')
    Object.defineProperty(window.document, 'timeline', { configurable: true, value: { currentTime: 500 } })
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

    let updateCommits = 0

    const onRender: ProfilerOnRenderCallback = (_id, phase) => {
      if (phase !== 'mount') {
        updateCommits += 1
      }
    }

    try {
      const { container, unmount } = render(
        <Profiler id="glyph-spinner" onRender={onRender}>
          <GlyphSpinner spinner="braille" />
          <GlyphSpinner ariaLabel="Loading second" spinner="braille" />
        </Profiler>
      )

      expect(vi.getTimerCount()).toBe(0)
      const strips = Array.from(container.querySelectorAll<HTMLElement>('.glyph-spinner__strip'))

      expect(strips[0]?.getAttribute('data-animating')).toBe('true')
      expect(created).toHaveLength(2)
      expect(created[0]?.keyframes).toEqual([
        { transform: 'translateY(0)' },
        { transform: `translateY(${-1.5 * BRAILLE.frames.length}em)` }
      ])
      expect(created[0]?.options).toEqual({
        duration: BRAILLE.frames.length * BRAILLE.interval,
        easing: `steps(${BRAILLE.frames.length})`,
        iterations: Number.POSITIVE_INFINITY
      })
      expect(created[0]?.startTime).toBe(0)
      expect(created[1]?.startTime).toBe(0)

      vi.advanceTimersByTime(5_000)

      expect(vi.getTimerCount()).toBe(0)
      expect(updateCommits).toBe(0)

      unmount()
      expect(created[0]?.cancel).toHaveBeenCalledTimes(1)
      expect(created[1]?.cancel).toHaveBeenCalledTimes(1)
      expect(vi.getTimerCount()).toBe(0)
    } finally {
      window.HTMLElement.prototype.animate = origAnimate
      if (origTimeline) {
        Object.defineProperty(window.document, 'timeline', origTimeline)
      } else {
        delete (window.document as unknown as { timeline?: unknown }).timeline
      }
    }
  })

  it('pauses while its kept-alive pane is hidden, and resumes when shown', () => {
    const { rerender } = render(
      <PaneVisibleContext.Provider value={false}>
        <GlyphSpinner spinner="braille" />
      </PaneVisibleContext.Provider>
    )

    const viewport = () => screen.getByRole('status', { name: 'Loading' }).querySelector('.glyph-spinner')

    expect(viewport()?.getAttribute('data-paused')).toBe('true')

    rerender(
      <PaneVisibleContext.Provider value>
        <GlyphSpinner spinner="braille" />
      </PaneVisibleContext.Provider>
    )

    expect(viewport()?.hasAttribute('data-paused')).toBe(false)
  })

  it('hides the decorative frames from assistive tech', () => {
    render(<GlyphSpinner spinner="braille" />)

    // role="status" is a live region. The frames must not be announced — the
    // old implementation rewrote this region's text ~12x/second.
    const status = screen.getByRole('status', { name: 'Loading' })

    expect(status.querySelector('.glyph-spinner')?.getAttribute('aria-hidden')).toBe('true')
  })

  it('pauses on request while staying mounted', () => {
    // For a caller that keeps the spinner in the tree through a fade-out and
    // does not want it animating once the wait is over.
    const { rerender } = render(<GlyphSpinner paused spinner="braille" />)
    const viewport = () => screen.getByRole('status', { name: 'Loading' }).querySelector('.glyph-spinner')

    expect(viewport()?.getAttribute('data-paused')).toBe('true')

    rerender(<GlyphSpinner paused={false} spinner="braille" />)

    expect(viewport()?.hasAttribute('data-paused')).toBe(false)
  })

  it('freezes the current frame via animation.pause() when paused, drops data-animating, and resumes in phase', () => {
    const created: Array<{
      cancel: ReturnType<typeof vi.fn>
      pause: ReturnType<typeof vi.fn>
      play: ReturnType<typeof vi.fn>
      startTime: unknown
    }> = []
    const origAnimate = window.HTMLElement.prototype.animate
    const origTimeline = Object.getOwnPropertyDescriptor(window.document, 'timeline')
    Object.defineProperty(window.document, 'timeline', { configurable: true, value: { currentTime: 640 } })
    window.HTMLElement.prototype.animate = vi.fn(() => {
      const rec = { cancel: vi.fn(), pause: vi.fn(), play: vi.fn(), startTime: null as unknown }
      created.push(rec)

      return rec as unknown as Animation
    })

    try {
      const { rerender, unmount } = render(<GlyphSpinner spinner="braille" />)
      expect(created).toHaveLength(1)
      expect(strip().getAttribute('data-animating')).toBe('true')

      // Caller pause holds the current frame without cancelling.
      rerender(<GlyphSpinner paused spinner="braille" />)
      expect(created[0]?.pause).toHaveBeenCalledTimes(1)
      expect(created[0]?.cancel).not.toHaveBeenCalled()
      expect(strip().getAttribute('data-animating')).toBeNull()

      // Resuming re-anchors startTime = 0 to rejoin the shared phase and plays.
      created[0]!.startTime = 999
      rerender(<GlyphSpinner paused={false} spinner="braille" />)
      expect(created).toHaveLength(1)
      expect(created[0]?.startTime).toBe(0)
      expect(created[0]?.play).toHaveBeenCalledTimes(1)
      expect(strip().getAttribute('data-animating')).toBe('true')

      // Collapsing the enclosing split cancels the animation so no paused animation leaks.
      rerender(
        <SplitVisibleContext.Provider value={false}>
          <GlyphSpinner spinner="braille" />
        </SplitVisibleContext.Provider>
      )
      expect(created[0]?.cancel).toHaveBeenCalledTimes(1)
      expect(strip().getAttribute('data-animating')).toBeNull()

      unmount()
    } finally {
      window.HTMLElement.prototype.animate = origAnimate
      if (origTimeline) {
        Object.defineProperty(window.document, 'timeline', origTimeline)
      } else {
        delete (window.document as unknown as { timeline?: unknown }).timeline
      }
    }
  })

  it('sizes its clip window above the fallback braille ink', () => {
    // Braille is drawn by a system fallback face whose ink is ~1.33em tall; a
    // 1em window cut the bottom row of dots off (see glyph-spinner.css).
    render(<GlyphSpinner spinner="braille" />)

    const viewport = screen.getByRole('status', { name: 'Loading' }).querySelector<HTMLElement>('.glyph-spinner')

    expect(viewport?.style.getPropertyValue('--glyph-spinner-frame-height')).toBe(GLYPH_SPINNER_FRAME_HEIGHT)
    expect(parseFloat(GLYPH_SPINNER_FRAME_HEIGHT)).toBeGreaterThan(1.25)
  })
})
