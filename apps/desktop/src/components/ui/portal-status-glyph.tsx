import './portal-status-glyph.css'

import { useEffect, useRef } from 'react'

import { usePaneVisible } from '@/components/pane-shell/pane-visibility'
import { createRendererLoopPauseController, RENDERER_ANIMATIONS_PAUSED_ATTRIBUTE } from '@/lib/renderer-loop-pause'
import { cn } from '@/lib/utils'
import type { SessionDotState } from '@/store/session-dot-state'

export type PortalGlyphState = SessionDotState | 'done' | 'failed'

type LiveGlyphKind = 'orbit' | 'spin'

// Fallback durations used only when portal motion tokens are absent (e.g. jsdom
// or classic shell); in the Portal shell, tokens/motion.css is authoritative.
const FALLBACK_PERIOD_MS: Record<LiveGlyphKind, number> = {
  orbit: 2200,
  spin: 1200
}
const PERIOD_TOKEN: Record<LiveGlyphKind, string> = {
  orbit: '--portal-motion-orbit',
  spin: '--portal-motion-spin'
}
const DURATION_RE = /^(\d+(?:\.\d+)?|\.\d+)(m?s)$/
// 12 Hz (~83ms) moves the 11px spin arc ~1.9px and orbit ring ~1.0px per tick,
// so both still read as a steady turn while Chromium's compositor sleeps between ticks.
const TICK_INTERVAL_MS = Math.round(1000 / 12)
const REDUCED_MOTION_QUERY = '(prefers-reduced-motion: reduce)'

interface GlyphSubscriber {
  element: SVGSVGElement
  periodMs: number
}

// One shared clock for every visible live glyph. Running infinite CSS
// animations (even with `steps()`) keeps Chromium's compositor scheduler
// waking on every display frame; driving `style.transform` from one ref-counted
// timer paints all visible glyphs in phase at 12 Hz and stops completely when
// none is visible or when the window is paused. Hidden keep-alive panes gate
// subscription via `usePaneVisible()`, so every subscriber here is eligible.
const glyphSubscribers = new Set<GlyphSubscriber>()
let sharedPauseController: ReturnType<typeof createRendererLoopPauseController> | null = null
let sharedPausedObserver: MutationObserver | null = null
let sharedReducedMotionQuery: MediaQueryList | null = null
let sharedTimer = 0
let lastTickAt: null | number = null

function nowMs(): number {
  return typeof performance !== 'undefined' ? performance.now() : Date.now()
}

function parseDurationMs(raw: string): null | number {
  const match = DURATION_RE.exec(raw.trim())

  if (!match) {
    return null
  }

  const value = Number(match[1])

  if (!Number.isFinite(value) || value <= 0) {
    return null
  }

  return match[2] === 'ms' ? value : value * 1000
}

function readPeriodMs(element: SVGSVGElement, kind: LiveGlyphKind): number {
  if (typeof window.getComputedStyle === 'function') {
    const fromElement = parseDurationMs(window.getComputedStyle(element).getPropertyValue('--indicator-period'))

    if (fromElement !== null) {
      return fromElement
    }

    const fromRoot = parseDurationMs(
      window.getComputedStyle(document.documentElement).getPropertyValue(PERIOD_TOKEN[kind])
    )

    if (fromRoot !== null) {
      return fromRoot
    }
  }

  return FALLBACK_PERIOD_MS[kind]
}

function rotationFor(now: number, periodMs: number): string {
  const phase = ((now % periodMs) + periodMs) % periodMs
  const degrees = Math.round((phase / periodMs) * 360) % 360

  return `rotate(${degrees}deg)`
}

function isReducedMotion(): boolean {
  return Boolean(sharedReducedMotionQuery?.matches)
}

function isClockPaused(): boolean {
  return (
    Boolean(sharedPauseController?.isPaused()) ||
    document.documentElement.hasAttribute(RENDERER_ANIMATIONS_PAUSED_ATTRIBUTE) ||
    isReducedMotion()
  )
}

function paintEntry(entry: GlyphSubscriber, now: number): void {
  const next = rotationFor(now, entry.periodMs)

  if (entry.element.style.transform !== next) {
    entry.element.style.transform = next
  }
}

function stopSharedTimer(): void {
  if (sharedTimer !== 0) {
    window.clearTimeout(sharedTimer)
    sharedTimer = 0
  }

  lastTickAt = null
}

function tick(): void {
  sharedTimer = 0

  if (glyphSubscribers.size === 0 || isClockPaused()) {
    lastTickAt = null

    return
  }

  const now = nowMs()

  for (const entry of glyphSubscribers) {
    paintEntry(entry, now)
  }

  lastTickAt = now
  sharedTimer = window.setTimeout(tick, TICK_INTERVAL_MS)
}

function syncClock(): void {
  stopSharedTimer()

  if (glyphSubscribers.size === 0) {
    return
  }

  if (isClockPaused()) {
    if (isReducedMotion()) {
      for (const entry of glyphSubscribers) {
        entry.element.style.transform = ''
      }
    }

    return
  }

  tick()
}

function attachSharedListeners(): void {
  sharedPauseController = createRendererLoopPauseController(syncClock)

  if (typeof MutationObserver !== 'undefined') {
    sharedPausedObserver = new MutationObserver(syncClock)
    sharedPausedObserver.observe(document.documentElement, {
      attributeFilter: [RENDERER_ANIMATIONS_PAUSED_ATTRIBUTE],
      attributes: true
    })
  }

  if (typeof window.matchMedia === 'function') {
    sharedReducedMotionQuery = window.matchMedia(REDUCED_MOTION_QUERY)
    sharedReducedMotionQuery.addEventListener?.('change', syncClock)
  }
}

function detachSharedListeners(): void {
  stopSharedTimer()
  sharedPauseController?.dispose()
  sharedPauseController = null
  sharedPausedObserver?.disconnect()
  sharedPausedObserver = null
  sharedReducedMotionQuery?.removeEventListener?.('change', syncClock)
  sharedReducedMotionQuery = null
}

function subscribeGlyph(entry: GlyphSubscriber): () => void {
  glyphSubscribers.add(entry)

  if (glyphSubscribers.size === 1) {
    attachSharedListeners()
  }

  if (!isClockPaused()) {
    const timestamp = sharedTimer !== 0 && lastTickAt !== null ? lastTickAt : nowMs()

    paintEntry(entry, timestamp)

    if (sharedTimer === 0) {
      lastTickAt = timestamp
      sharedTimer = window.setTimeout(tick, TICK_INTERVAL_MS)
    }
  }

  return () => {
    glyphSubscribers.delete(entry)
    entry.element.style.transform = ''

    if (glyphSubscribers.size === 0) {
      detachSharedListeners()
    }
  }
}

function liveGlyphKind(state: PortalGlyphState): LiveGlyphKind | null {
  if (state === 'working' || state === 'stalled') {
    return 'spin'
  }

  if (state === 'delegating' || state === 'background') {
    return 'orbit'
  }

  return null
}

/** Portal redesign live status glyph (arc spinner, orbit ring, done, error, or dot).
 *  Shared by the Portal sidebar and the chat transcript wait row so both surfaces
 *  speak the same visual language. Decorative (`aria-hidden="true"`). */
export function PortalStatusGlyph({ state, className }: { state: PortalGlyphState; className?: string }) {
  const paneVisible = usePaneVisible()
  const svgRef = useRef<SVGSVGElement>(null)
  const kind = liveGlyphKind(state)

  useEffect(() => {
    if (!paneVisible || kind === null) {
      return
    }

    const element = svgRef.current

    if (!element) {
      return
    }

    return subscribeGlyph({ element, periodMs: readPeriodMs(element, kind) })
  }, [paneVisible, kind])

  if (state === 'working' || state === 'stalled') {
    return (
      <svg
        aria-hidden="true"
        className={cn('portal-indicator-glyph portal-indicator-spin', className)}
        data-glyph="spinner"
        ref={svgRef}
        viewBox="0 0 10 10"
      >
        <circle cx="5" cy="5" fill="none" r="4" stroke="currentColor" strokeOpacity="0.25" strokeWidth="1.6" />
        <path d="M5 1a4 4 0 0 1 4 4" fill="none" stroke="currentColor" strokeLinecap="round" strokeWidth="1.6" />
      </svg>
    )
  }

  if (state === 'delegating' || state === 'background') {
    return (
      <svg
        aria-hidden="true"
        className={cn('portal-indicator-glyph portal-indicator-orbit', className)}
        data-glyph="orbit"
        ref={svgRef}
        viewBox="0 0 10 10"
      >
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
    )
  }

  if (state === 'done') {
    return (
      <svg aria-hidden="true" className={cn('portal-indicator-glyph portal-indicator-done', className)} viewBox="0 0 10 10">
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
      <svg aria-hidden="true" className={cn('portal-indicator-glyph portal-indicator-error', className)} viewBox="0 0 10 10">
        <path
          d="M2.5 2.5l5 5M7.5 2.5l-5 5"
          fill="none"
          stroke="currentColor"
          strokeLinecap="round"
          strokeWidth="1.6"
        />
      </svg>
    )
  }

  if (state === 'needs-input') {
    return <span aria-hidden="true" className={cn('portal-indicator-dot portal-indicator-dot--attention', className)} data-glyph="dot" />
  }

  if (state === 'unread') {
    return <span aria-hidden="true" className={cn('portal-indicator-dot portal-indicator-dot--unread', className)} data-glyph="dot" />
  }

  return null
}
