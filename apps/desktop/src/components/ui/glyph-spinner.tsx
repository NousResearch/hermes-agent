import './glyph-spinner.css'

import { type CSSProperties, useEffect, useRef } from 'react'
import spinners, { type BrailleSpinnerName as SpinnerName } from 'unicode-animations'

import { usePaneVisible, useSplitVisible } from '@/components/pane-shell/pane-visibility'
import { type CompositorStepAnimationHandle, createCompositorStepAnimation } from '@/lib/shared-activity-clock'
import { cn } from '@/lib/utils'

export type { SpinnerName }

/**
 * Height of one animation frame / the visible clip window.
 *
 * Braille comes from a system fallback face whose ink is roughly 1.33em tall
 * (a 12px face measures 12px ascent + 4px descent), so the old 1em window cut
 * the bottom row of dots off — worst in the 14px tool-row cell, where the glyph
 * is also set at 0.95rem. 1.5em gives the ink room; `glyph-spinner.css` gives
 * the extra height back to layout with negative block margins, so callers that
 * size the cell (1rem run-summary icon, 0.875rem tool glyph) are unaffected.
 */
const GLYPH_SPINNER_FRAME_HEIGHT_EM = 1.5
export const GLYPH_SPINNER_FRAME_HEIGHT = `${GLYPH_SPINNER_FRAME_HEIGHT_EM}em`

interface NormalisedSpinner {
  frames: readonly string[]
  interval: number
}

// Some spinners ship multi-character frames. Pull the first cell so each
// frame fits in one monospace box — matches how the TUI uses them.
const FRAMES_BY_NAME: Record<SpinnerName, NormalisedSpinner> = (() => {
  const out = {} as Record<SpinnerName, NormalisedSpinner>

  for (const name of Object.keys(spinners) as SpinnerName[]) {
    const raw = spinners[name]

    out[name] = {
      frames: raw.frames.map(frame => [...frame][0] ?? '⠀'),
      interval: raw.interval
    }
  }

  return out
})()

interface GlyphSpinnerProps {
  ariaLabel?: string
  className?: string
  /** Hide the glyph when nearby visible text already announces the same state. */
  decorative?: boolean
  /** Freeze the animation while the spinner stays mounted — for a caller that
   *  keeps it in the tree through a fade-out and does not want it animating
   *  once it is no longer the thing being waited on. */
  paused?: boolean
  spinner?: SpinnerName
}

/**
 * One-char glyph spinner driven by `unicode-animations` (braille, orbit, scan,
 * etc. — pick any `spinner` name). Mirrors the spinner used by the Ink TUI so
 * the desktop and terminal experiences read the same visually. Renders inside
 * an `inline-flex` cell with `leading-none` and `items-center` so it sits
 * vertically centred inside its parent's line-box.
 *
 * Driven by `subscribeCompositorStepAnimation` in `shared-activity-clock.ts`
 * via a compositor-only Web Animation (`steps(N)`): every frame stays in the
 * DOM from mount as a vertical strip, running at the variant's exact original
 * cadence with zero JS timers, zero React re-renders, zero text-node writes,
 * and zero `animationiteration` main-thread syncs, while off-screen, hidden,
 * minimized, and reduced-motion spinners cancel and drop `will-change`.
 *
 * The outer cell keeps the exact classes it always had, so consumer sizing
 * (`size-3`, `text-[0.75rem]`, colour, opacity) lands unchanged; the 1em-tall
 * clipping viewport is centred inside it by the same `items-center` that used
 * to centre the single glyph.
 */
export function GlyphSpinner({
  ariaLabel = 'Loading',
  className,
  decorative = false,
  paused = false,
  spinner = 'braille'
}: GlyphSpinnerProps) {
  const spin = FRAMES_BY_NAME[spinner] ?? FRAMES_BY_NAME.braille!
  const paneVisible = usePaneVisible()
  const splitVisible = useSplitVisible()
  const visible = paneVisible && splitVisible
  const isPaused = paused || !visible
  const viewportRef = useRef<HTMLSpanElement | null>(null)
  const stripRef = useRef<HTMLSpanElement | null>(null)
  const handleBox = useRef<{ active: CompositorStepAnimationHandle | null }>({ active: null }).current
  const pausedRef = useRef(paused)
  pausedRef.current = paused
  const frameCount = spin.frames.length
  const durationMs = frameCount * spin.interval

  useEffect(() => {
    const viewport = viewportRef.current
    const strip = stripRef.current

    if (!viewport || !strip || !visible || frameCount <= 1) {
      if (strip) {
        delete strip.dataset.animating
      }

      return
    }

    // Use a concrete `em` length (never a percentage or `calc(var(...))`) so
    // Chromium keeps the `steps(N)` translate on the compositor thread without
    // layout-dependent fallback or `animationiteration` main-thread syncs.
    const handle = createCompositorStepAnimation({
      durationMs,
      initialPaused: pausedRef.current,
      keyframes: [
        { transform: 'translateY(0)' },
        { transform: `translateY(${-GLYPH_SPINNER_FRAME_HEIGHT_EM * frameCount}em)` }
      ],
      observe: viewport,
      steps: frameCount,
      target: strip
    })
    handleBox.active = handle

    return () => {
      handleBox.active = null
      handle.dispose()
    }
  }, [durationMs, frameCount, handleBox, visible])

  useEffect(() => {
    handleBox.active?.setPaused(paused)
  }, [handleBox, paused])

  return (
    <span
      aria-hidden={decorative || undefined}
      aria-label={decorative ? undefined : ariaLabel}
      className={cn('inline-flex items-center justify-center font-mono leading-none tabular-nums', className)}
      role={decorative ? undefined : 'status'}
    >
      {/* Hidden from assistive tech: the accessible name is the label above.
          The frames are decorative, and this is a live region — the old
          implementation rewrote its text ~12x/second, which would announce a
          new glyph on every tick. */}
      <span
        aria-hidden="true"
        className="glyph-spinner"
        data-paused={isPaused ? 'true' : undefined}
        ref={viewportRef}
        style={{ '--glyph-spinner-frame-height': GLYPH_SPINNER_FRAME_HEIGHT } as CSSProperties}
      >
        <span className="glyph-spinner__strip" ref={stripRef}>
          {spin.frames.map((frame, index) => (
            <span className="glyph-spinner__frame" key={`${index}:${frame}`}>
              {frame}
            </span>
          ))}
        </span>
      </span>
    </span>
  )
}
