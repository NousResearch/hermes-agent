import './review-note.css'

import { MessagePrimitive, useAuiState } from '@assistant-ui/react'
import { type CSSProperties, type FC, type RefObject, useEffect, useLayoutEffect, useRef, useState } from 'react'

import { FileEditCard } from '@/components/chat/file-edit-card'
import { SCAFFOLD_LABEL_CLASS } from '@/components/chat/scaffold-row'
import { ToolIcon } from '@/components/ui/tool-icon'
import { claimReviewEntrance, REVIEW_ENTRANCE_DURATION_MS, settleReviewEntrance } from '@/lib/review-entrance'
import { cn } from '@/lib/utils'

import { drawerAnimationsPaused, useDrawerMotionInstant } from '../tool/drawer'

/**
 * The one-shot entrance of a newly arriving self-improvement review
 * (HADESK-590), in ms from first appearance. One continuous reveal: the glyph
 * fades in place, the title is uncovered left to right behind a fine pixel
 * shimmer that starts before the glyph is done, and the details fade in as one
 * unit while the last letters still glitter. Every layer is the finished row
 * from the first frame — only opacity and a mask move — so nothing reflows.
 */
export const REVIEW_ENTRANCE_TIMING = {
  iconFade: { delay: 0, duration: 200 },
  /** The leading edge of the sweep crosses the title over `cross` ms. */
  titleSweep: { delay: 35, cross: 480 },
  /** Last glitter on the final letters fades out by here. */
  sparkleSettle: 740,
  detailFade: { delay: 550, duration: 400 }
} as const

/** Width of the dithered reveal band, as a fraction of the title's width. */
const SWEEP_BAND = 0.22
/** The sweep runs until the band's trailing (solid) edge has also cleared the title. */
const SWEEP_DURATION = REVIEW_ENTRANCE_TIMING.titleSweep.cross * (1 + SWEEP_BAND)

/**
 * Sweep progress over its run, as [time fraction, progress] stops: a soft
 * start (the first pixels glint before a letter is legible), then a steady
 * carry across the title. Shared by the CSS mask (as a `linear()` easing) and
 * the sparkle canvas, so the glitter rides the same front the mask draws.
 */
const SWEEP_CURVE: ReadonlyArray<readonly [number, number]> = [
  [0, 0],
  [0.11, 0.02],
  [0.2, 0.075],
  [0.325, 0.2],
  [0.45, 0.35],
  [0.62, 0.54],
  [0.79, 0.78],
  [1, 1]
]

const SWEEP_EASING = `linear(${SWEEP_CURVE.map(([at, value]) => `${value} ${at * 100}%`).join(', ')})`

function sweepProgress(fraction: number): number {
  const x = Math.min(1, Math.max(0, fraction))

  for (let index = 1; index < SWEEP_CURVE.length; index += 1) {
    const [x1, y1] = SWEEP_CURVE[index]

    if (x <= x1) {
      const [x0, y0] = SWEEP_CURVE[index - 1]

      return y0 + ((y1 - y0) * (x - x0)) / (x1 - x0)
    }
  }

  return 1
}

/** Texels per side of the dither tile in review-note.css. */
const DITHER_TILE = 40

function devicePixelRatioOf(): number {
  return typeof window !== 'undefined' ? Math.max(1, Math.round(window.devicePixelRatio || 1)) : 1
}

type Phase = 'playing' | 'settled'

interface ReviewNoteProps {
  label: string
  detail: string
  changes?: Array<{ action: string; file?: string; name: string; new?: string; old?: string }>
}

function skillUnifiedDiff(change: { new?: string; old?: string }): string {
  const linesOf = (text: string | undefined, mark: '-' | '+') => {
    if (!text) {
      return []
    }

    const lines = text.split('\n')

    if (lines.length > 1 && lines[lines.length - 1] === '') {
      lines.pop()
    }

    return lines.map(line => `${mark}${line}`)
  }

  return [...linesOf(change.old, '-'), ...linesOf(change.new, '+')].join('\n')
}

export const ReviewNote: FC<ReviewNoteProps> = ({ label, detail, changes }) => {
  const messageId = useAuiState(s => s.message.id)
  const instant = useDrawerMotionInstant()
  const titleRef = useRef<HTMLSpanElement>(null)
  const [diffOpen, setDiffOpen] = useState(false)

  // Claimed once per mount. The claim is idempotent within the entrance's
  // timeline, so a StrictMode double render or a quick remount resumes the
  // same clock instead of starting over.
  const [offset] = useState(() => (drawerAnimationsPaused() ? null : claimReviewEntrance(messageId)))
  const [phase, setPhase] = useState<Phase>(offset === null ? 'settled' : 'playing')
  const playing = phase === 'playing' && !instant

  // Reduced motion or a paused renderer — at mount or mid-flight — lands the
  // finished row at once and spends the entrance for good.
  useEffect(() => {
    if (instant) {
      settleReviewEntrance(messageId)
      setPhase('settled')
    }
  }, [instant, messageId])

  useEffect(() => {
    if (!playing || offset === null) {
      return
    }

    const timer = window.setTimeout(
      () => {
        settleReviewEntrance(messageId)
        setPhase('settled')
      },
      Math.max(0, REVIEW_ENTRANCE_DURATION_MS - offset)
    )

    return () => window.clearTimeout(timer)
  }, [messageId, offset, playing])

  const style = playing
    ? ({
        '--review-entrance-offset': `${-(offset ?? 0)}ms`,
        '--review-entrance-icon-delay': `${REVIEW_ENTRANCE_TIMING.iconFade.delay}ms`,
        '--review-entrance-icon-duration': `${REVIEW_ENTRANCE_TIMING.iconFade.duration}ms`,
        '--review-entrance-sweep-delay': `${REVIEW_ENTRANCE_TIMING.titleSweep.delay}ms`,
        '--review-entrance-sweep-duration': `${SWEEP_DURATION}ms`,
        '--review-entrance-sweep-easing': SWEEP_EASING,
        '--review-entrance-sweep-band': `${SWEEP_BAND * 100}%`,
        // The dither tile is 40 texels; one texel per device pixel keeps the grain fine at any DPR.
        '--review-entrance-grain': `${DITHER_TILE / devicePixelRatioOf()}px`,
        '--review-entrance-detail-delay': `${REVIEW_ENTRANCE_TIMING.detailFade.delay}ms`,
        '--review-entrance-detail-duration': `${REVIEW_ENTRANCE_TIMING.detailFade.duration}ms`
      } as CSSProperties)
    : undefined

  return (
    <div className="flex w-full min-w-0 flex-col self-start">
    <MessagePrimitive.Root
      className="review-entrance relative flex w-full min-w-0 max-w-full items-start gap-1.5 self-start py-0.5"
      data-review-entrance={playing ? 'playing' : 'settled'}
      data-role="system"
      data-slot="aui_system-message-root"
      style={style}
    >
      <span className="tool-memory-legendary-glyph review-entrance-glyph flex h-(--conversation-line-height) w-3.5 shrink-0 items-center justify-center">
        <ToolIcon className="text-(--tool-memory-legendary-icon)" name="brain" size="0.875rem" />
      </span>
      <span
        className={cn(
          SCAFFOLD_LABEL_CLASS,
          'tool-memory-legendary-title review-entrance-title shrink-0 text-transparent'
        )}
        ref={titleRef}
      >
        {label}
      </span>
      {detail && (
        <span
          className={cn(
            SCAFFOLD_LABEL_CLASS,
            'tool-memory-legendary-meta review-entrance-detail min-w-0 wrap-anywhere'
          )}
        >
          {detail}
        </span>
      )}
      {changes?.length ? (
        <button
          className={cn(SCAFFOLD_LABEL_CLASS, 'shrink-0 text-(--ui-text-tertiary)')}
          onClick={() => setDiffOpen(open => !open)}
          type="button"
        >
          {diffOpen ? 'hide' : 'diff'}
        </button>
      ) : null}
      {playing && offset !== null && <ReviewSparkles offset={offset} titleRef={titleRef} />}
    </MessagePrimitive.Root>
    {diffOpen && changes?.length ? (
      <div className="flex w-full min-w-0 flex-col gap-2 py-1 pl-5" data-slot="aui_review-diff">
        {changes.map((change, index) => {
          const diff = skillUnifiedDiff(change)

          if (!diff) {
            return null
          }

          return (
            <FileEditCard
              diff={diff}
              key={`${change.name}-${change.file ?? ''}-${index}`}
              path={change.file || 'SKILL.md'}
              title={change.file || change.name}
            />
          )
        })}
      </div>
    ) : null}
    </div>
  )
}

// ── Pixel shimmer ────────────────────────────────────────────────────────────

/** Leading/trailing edge of the reveal band at `t` ms, as fractions of the title width. */
export function reviewSweepEdges(t: number): { lead: number; trail: number } {
  const progress = sweepProgress((t - REVIEW_ENTRANCE_TIMING.titleSweep.delay) / SWEEP_DURATION)
  const lead = progress * (1 + SWEEP_BAND)

  return { lead, trail: lead - SWEEP_BAND }
}

interface Sparkle {
  born: number
  life: number
  x: number
  y: number
  drift: number
  size: number
  color: number
  phase: number
}

/** The sparkle palette, read from the row's tokens so it follows the theme. */
const SPARKLE_COLOR_VARS = [
  '--review-entrance-sparkle-gold',
  '--review-entrance-sparkle-peach',
  '--review-entrance-sparkle-rose',
  '--review-entrance-sparkle-lavender',
  '--review-entrance-sparkle-glint'
]

function resolvePalette(probe: HTMLElement): string[] {
  const resolved = SPARKLE_COLOR_VARS.map(name => {
    probe.style.color = `var(${name})`

    return getComputedStyle(probe).color
  })

  probe.style.color = ''

  return resolved
}

const SPARKLE_RATE = 0.4
const SPARKLE_MIN_LIFE = 90
const SPARKLE_MAX_LIFE = 220

/** Spawn rate (sparkles per ms) at `t`: steady on the sweep, tapering to zero in time for every
 *  newly spawned sparkle to finish by `REVIEW_ENTRANCE_TIMING.sparkleSettle`. */
export function sparkleSpawnRate(t: number): number {
  const { delay } = REVIEW_ENTRANCE_TIMING.titleSweep
  const sweepEnd = delay + SWEEP_DURATION
  const spawnCutoff = Math.max(sweepEnd, REVIEW_ENTRANCE_TIMING.sparkleSettle - SPARKLE_MIN_LIFE)

  if (t < delay || t >= spawnCutoff) {
    return 0
  }

  if (t <= sweepEnd) {
    // Ramp in with the front: a handful of specks first, not a column at the title's left edge.
    return SPARKLE_RATE * Math.min(1, reviewSweepEdges(t).lead / 0.25)
  }

  const tail = (t - sweepEnd) / Math.max(1, spawnCutoff - sweepEnd)

  return tail >= 1 ? 0 : SPARKLE_RATE * (1 - tail) * (1 - tail)
}

/** Lifetime (ms) for a sparkle born at `t`, capped so `t + life <= sparkleSettle`. */
export function sparkleLifetime(t: number, sample = Math.random()): number {
  const remaining = REVIEW_ENTRANCE_TIMING.sparkleSettle - t

  if (remaining <= 0) {
    return 0
  }

  return Math.min(SPARKLE_MIN_LIFE + sample * (SPARKLE_MAX_LIFE - SPARKLE_MIN_LIFE), remaining)
}

/**
 * Decorative glitter riding the reveal front: 1–2px pixels in the title's
 * gold → peach → rose → lavender, twinkling briefly and drifting up. Drawn on
 * an aria-hidden canvas laid over the title, so the live text stays the only
 * thing assistive tech reads. Unmounts with the entrance.
 */
const ReviewSparkles: FC<{ offset: number; titleRef: RefObject<HTMLSpanElement | null> }> = ({ offset, titleRef }) => {
  const canvasRef = useRef<HTMLCanvasElement>(null)

  useLayoutEffect(() => {
    const canvas = canvasRef.current
    const title = titleRef.current
    const root = canvas?.parentElement

    if (!canvas || !title || !root) {
      return
    }

    const context = typeof canvas.getContext === 'function' ? canvas.getContext('2d') : null

    if (!context) {
      return
    }

    const titleRect = title.getBoundingClientRect()
    const rootRect = root.getBoundingClientRect()
    const width = titleRect.width
    const height = titleRect.height

    if (width <= 0 || height <= 0) {
      return
    }

    // Room for glitter above the cap height and a little past the last letter.
    const padX = Math.round(height * 0.5)
    const padTop = Math.round(height * 0.75)
    const padBottom = Math.round(height * 0.35)
    const canvasWidth = width + padX * 2
    const canvasHeight = height + padTop + padBottom
    const dpr = devicePixelRatioOf()

    canvas.style.left = `${titleRect.left - rootRect.left - padX}px`
    canvas.style.top = `${titleRect.top - rootRect.top - padTop}px`
    canvas.style.width = `${canvasWidth}px`
    canvas.style.height = `${canvasHeight}px`
    canvas.width = canvasWidth * dpr
    canvas.height = canvasHeight * dpr

    const palette = resolvePalette(canvas)
    const sparkles: Sparkle[] = []
    const origin = performance.now() - offset
    let last = offset
    let carry = 0
    let frame = 0

    const spawn = (t: number) => {
      const life = sparkleLifetime(t)

      if (life <= 0) {
        return
      }

      const { lead, trail } = reviewSweepEdges(t)
      const front = Math.min(1, Math.max(lead, 0.06))
      const back = Math.max(0, Math.min(1, trail))
      // Mostly on the band, a few on just-revealed letters behind it.
      const behind = back - Math.random() * 0.08
      // Before the band has cleared the first letter there is nothing behind it to glint on.
      const along = Math.random() < 0.7 || behind < 0 ? back + (front - back) * Math.sqrt(Math.random()) : behind
      const x = padX + Math.max(0, Math.min(1, along)) * width
      const y = padTop + height * (-0.55 + Math.random() * 1.6)

      sparkles.push({
        born: t,
        life,
        x,
        y,
        drift: -(0.004 + Math.random() * 0.018),
        // Device pixels: the shimmer is a fine 1–2px grain at any zoom.
        size: Math.random() < 0.6 ? 1 : Math.max(1, Math.min(2, dpr)),
        color: Math.random() < 0.35 ? palette.length - 1 : Math.floor(Math.random() * (palette.length - 1)),
        phase: Math.random() * Math.PI * 2
      })
    }

    const draw = (now: number) => {
      const t = now - origin
      const dt = Math.max(0, t - last)
      last = t

      carry += sparkleSpawnRate(t) * dt

      while (carry >= 1) {
        carry -= 1
        spawn(t)
      }

      context.clearRect(0, 0, canvas.width, canvas.height)

      for (let index = sparkles.length - 1; index >= 0; index -= 1) {
        const sparkle = sparkles[index]
        const age = t - sparkle.born

        if (age >= sparkle.life) {
          sparkles.splice(index, 1)

          continue
        }

        const envelope = Math.sin((Math.PI * age) / sparkle.life)
        const twinkle = 0.65 + 0.35 * Math.abs(Math.sin(age * 0.045 + sparkle.phase))
        const size = sparkle.size
        const px = Math.round(sparkle.x * dpr)
        const py = Math.round((sparkle.y + sparkle.drift * age) * dpr)

        context.globalAlpha = Math.max(0, Math.min(1, envelope * twinkle))
        context.fillStyle = palette[sparkle.color] ?? palette[0]
        context.fillRect(px, py, size, size)
      }

      context.globalAlpha = 1

      if (t < REVIEW_ENTRANCE_TIMING.sparkleSettle || sparkles.length > 0) {
        frame = requestAnimationFrame(draw)
      }
    }

    frame = requestAnimationFrame(draw)

    return () => cancelAnimationFrame(frame)
  }, [offset, titleRef])

  return (
    <canvas
      aria-hidden="true"
      className="review-entrance-sparkles"
      data-slot="review-entrance-sparkles"
      ref={canvasRef}
    />
  )
}
