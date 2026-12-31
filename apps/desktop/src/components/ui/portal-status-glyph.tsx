import './portal-status-glyph.css'

import { useEffect, useRef } from 'react'

import { usePaneVisible, useSplitVisible } from '@/components/pane-shell/pane-visibility'
import { subscribeCompositorStepAnimation } from '@/lib/shared-activity-clock'
import { cn } from '@/lib/utils'
import type { SessionDotState } from '@/store/session-dot-state'

export type PortalGlyphState = SessionDotState | 'done' | 'failed' | 'looping' | 'looping-unread'

// Match origin/main's exact motion tokens: --portal-motion-spin (1.2 s) with
// steps(29) (24.17 steps/s) and --portal-motion-orbit (2.2 s) with steps(53)
// (24.09 steps/s). Keep these in sync with tokens/motion.css.
const SPIN_DURATION_MS = 1_200
const SPIN_STEPS = 29
const ORBIT_DURATION_MS = 2_200
const ORBIT_STEPS = 53
// A waiting /loop can sit for hours: a slow turn at 12 steps a second, half the running glyphs' cost.
const LOOP_DURATION_MS = 4_000
const LOOP_STEPS = 48
const ROTATE_KEYFRAMES: Keyframe[] = [{ transform: 'rotate(0deg)' }, { transform: 'rotate(360deg)' }]

/** Portal redesign live status glyph (arc spinner, orbit ring, done, error, or dot).
 *  Shared by the Portal sidebar and the chat transcript wait row so both surfaces
 *  speak the same visual language. Decorative (`aria-hidden="true"`).
 *
 *  Live variants wrap the `<svg>` in an HTML `<span>` so Chromium composites the
 *  stepped rotation on the compositor thread (animating an `<svg>` directly falls
 *  back to main-thread style recalc + Layerize on every frame) and drive it via
 *  Web Animations (`steps(N)`, synced `startTime = 0`) so cycle boundaries stay
 *  off the main thread while off-screen/hidden glyphs pause and drop their layer. */
export function PortalStatusGlyph({ state, className }: { state: PortalGlyphState; className?: string }) {
  const layerRef = useRef<HTMLSpanElement | null>(null)
  const inVisiblePane = usePaneVisible()
  const inVisibleSplit = useSplitVisible()
  const paneVisible = inVisiblePane && inVisibleSplit
  const isSpin = state === 'working' || state === 'stalled'
  const isOrbit = state === 'delegating' || state === 'background'
  const isLoop = state === 'looping' || state === 'looping-unread'
  const durationMs = isSpin ? SPIN_DURATION_MS : isOrbit ? ORBIT_DURATION_MS : isLoop ? LOOP_DURATION_MS : 0
  const steps = isSpin ? SPIN_STEPS : isOrbit ? ORBIT_STEPS : isLoop ? LOOP_STEPS : 0

  useEffect(() => {
    const el = layerRef.current

    if (!el || durationMs === 0 || !paneVisible) {
      return
    }

    return subscribeCompositorStepAnimation({
      durationMs,
      keyframes: ROTATE_KEYFRAMES,
      steps,
      target: el
    })
  }, [durationMs, paneVisible, steps])

  if (isSpin) {
    return (
      <span
        aria-hidden="true"
        className={cn('portal-indicator-glyph portal-indicator-layer portal-indicator-spin', className)}
        data-glyph="spinner"
        ref={layerRef}
      >
        <svg aria-hidden="true" className="portal-indicator-svg" viewBox="0 0 10 10">
          <circle cx="5" cy="5" fill="none" r="4" stroke="currentColor" strokeOpacity="0.25" strokeWidth="1.6" />
          <path d="M5 1a4 4 0 0 1 4 4" fill="none" stroke="currentColor" strokeLinecap="round" strokeWidth="1.6" />
        </svg>
      </span>
    )
  }

  if (isOrbit) {
    return (
      <span
        aria-hidden="true"
        className={cn('portal-indicator-glyph portal-indicator-layer portal-indicator-orbit', className)}
        data-glyph="orbit"
        ref={layerRef}
      >
        <svg aria-hidden="true" className="portal-indicator-svg" viewBox="0 0 10 10">
          <circle
            cx="5"
            cy="5"
            fill="none"
            r="3.8"
            stroke="currentColor"
            strokeDasharray="1.6 2.4"
            strokeLinecap="round"
            strokeWidth="1.6"
          />
        </svg>
      </span>
    )
  }

  if (isLoop) {
    return (
      <span
        aria-hidden="true"
        className={cn('portal-indicator-glyph portal-indicator-layer portal-indicator-loop', className)}
        data-glyph="loop"
        ref={layerRef}
      >
        <svg aria-hidden="true" className="portal-indicator-svg" viewBox="0 0 10 10">
          <path
            d="M1.43 4.04A3.7 3.7 0 0 1 6.85 1.8M8.57 5.96A3.7 3.7 0 0 1 3.15 8.2"
            fill="none"
            stroke="currentColor"
            strokeLinecap="round"
            strokeWidth="1.2"
          />
          <path d="M8.57 3.84L7.43 0.23 5.93 3.17zM1.43 6.16L2.57 9.77 4.07 6.83z" fill="currentColor" />
          {state === 'looping-unread' ? <circle className="portal-indicator-loop-unread" cx="5" cy="5" r="1.3" /> : null}
        </svg>
      </span>
    )
  }

  if (state === 'done') {
    return (
      <svg
        aria-hidden="true"
        className={cn('portal-indicator-glyph portal-indicator-done', className)}
        viewBox="0 0 10 10"
      >
        <path
          d="M2 5.2l2 2 4-4.4"
          fill="none"
          stroke="currentColor"
          strokeLinecap="round"
          strokeLinejoin="round"
          strokeWidth="1.6"
        />
      </svg>
    )
  }

  if (state === 'failed') {
    return (
      <svg
        aria-hidden="true"
        className={cn('portal-indicator-glyph portal-indicator-error', className)}
        viewBox="0 0 10 10"
      >
        <path d="M2.5 2.5l5 5M7.5 2.5l-5 5" fill="none" stroke="currentColor" strokeLinecap="round" strokeWidth="1.6" />
      </svg>
    )
  }

  if (state === 'needs-input') {
    return (
      <span
        aria-hidden="true"
        className={cn('portal-indicator-dot portal-indicator-dot--attention', className)}
        data-glyph="dot"
      />
    )
  }

  if (state === 'unread') {
    return (
      <span
        aria-hidden="true"
        className={cn('portal-indicator-dot portal-indicator-dot--unread', className)}
        data-glyph="dot"
      />
    )
  }

  return null
}
