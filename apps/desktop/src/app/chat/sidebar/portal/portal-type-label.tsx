import { type CSSProperties, useEffect, useLayoutEffect, useRef, useState } from 'react'

import { cn } from '@/lib/utils'

export type TypeLabelTone = 'attention' | 'brand' | 'muted' | 'primary'

export interface TypeLabelSegment {
  text: string
  tone?: TypeLabelTone
}

// HADESK-284 § 2 Type transition timings:
// old erases from its last letter back (14ms/letter, 70ms fade), ~140ms gap (70ms tail + 70ms quiet),
// new types in from its first letter (32ms/letter, 260ms fade + 3px shift).
export const TYPE_ERASE_STEP_MS = 14
export const TYPE_ERASE_TAIL_MS = 70
export const TYPE_GAP_MS = 70
export const TYPE_IN_STEP_MS = 32
export const TYPE_IN_TAIL_MS = 260

interface StoredTransition {
  signature: string
  live: boolean
  prevSegments: readonly TypeLabelSegment[]
  nextSegments: readonly TypeLabelSegment[]
  startedAt: number
  duration: number
  ew: number
  t0: number
  tw: number
  revealAt: number
}

const transitions = new Map<string, StoredTransition>()
// Mounted labels per slot. The record outlives a label only so its replacement can pick up where it
// left off; a slot no label shows any more is forgotten, so chats, projects and agents that leave the
// sidebar leave nothing behind.
const holders = new Map<string, number>()

export function clearTypeTransitions() {
  transitions.clear()
}

function holdSlot(slotKey: string): () => void {
  holders.set(slotKey, (holders.get(slotKey) ?? 0) + 1)

  return () => {
    const left = (holders.get(slotKey) ?? 1) - 1

    if (left > 0) {
      holders.set(slotKey, left)

      return
    }

    holders.delete(slotKey)
    // A live row swaps the wrapper around its label (`time` <-> `span`), unmounting the old label and
    // mounting the new one in the same commit: decide once that commit's effects have all run.
    queueMicrotask(() => {
      if (!holders.has(slotKey)) {
        transitions.delete(slotKey)
      }
    })
  }
}

export function typeTransitionDuration(
  oldLen: number,
  newLen: number
): {
  duration: number
  ew: number
  revealAt: number
  t0: number
  tw: number
} {
  const ew = oldLen * TYPE_ERASE_STEP_MS + TYPE_ERASE_TAIL_MS
  const t0 = ew + TYPE_GAP_MS
  const tw = newLen * TYPE_IN_STEP_MS + TYPE_IN_TAIL_MS
  const duration = t0 + tw
  const revealAt = oldLen * TYPE_ERASE_STEP_MS

  return { duration, ew, revealAt, t0, tw }
}

function prefersReducedMotion(): boolean {
  if (typeof document !== 'undefined' && document.documentElement.hasAttribute('data-renderer-animations-paused')) {
    return true
  }

  if (typeof window !== 'undefined' && typeof window.matchMedia === 'function') {
    return window.matchMedia('(prefers-reduced-motion: reduce)').matches
  }

  return false
}

function nowMs(): number {
  return typeof performance !== 'undefined' ? performance.now() : Date.now()
}

function signatureOf(segments: readonly TypeLabelSegment[]): string {
  return segments.map(segment => `${segment.tone ?? 'muted'}:${segment.text}`).join('|')
}

function charCount(segments: readonly TypeLabelSegment[]): number {
  let total = 0

  for (const segment of segments) {
    total += [...segment.text].length
  }

  return total
}

function renderSteadySegments(segments: readonly TypeLabelSegment[]) {
  return segments.map((segment, index) => (
    <span className="portal-type-seg" data-tone={segment.tone ?? 'muted'} key={`${index}-${segment.tone ?? 'muted'}`}>
      {segment.text}
    </span>
  ))
}

function renderLetterSegments(segments: readonly TypeLabelSegment[], direction: 'in' | 'out') {
  const total = charCount(segments)
  let offset = 0

  return segments.map((segment, segIndex) => {
    const chars = [...segment.text]
    const start = offset
    offset += chars.length

    return (
      <span className="portal-type-seg" data-tone={segment.tone ?? 'muted'} key={`${segIndex}-${direction}`}>
        {chars.map((ch, idx) => {
          const pos = start + idx
          const k = direction === 'out' ? total - 1 - pos : pos

          return (
            <span aria-hidden="true" className="portal-type-ch" key={pos} style={{ '--k': k } as CSSProperties}>
              {ch === ' ' ? '\u00A0' : ch}
            </span>
          )
        })}
      </span>
    )
  })
}

export interface PortalTypeLabelProps {
  slotKey: string
  segments: readonly TypeLabelSegment[]
  align?: 'end' | 'start'
  /** False for settled timestamps so routine clock ticks (`2m` -> `3m`) update silently,
   *  while any transition entering or leaving a live state plays the Type animation. */
  live?: boolean
  className?: string
  onTransitionStart?: (revealAtMs: number) => void
}

/** Fixed-slot label with per-letter erase/type transition (HADESK-284 § 2).
 *  Active transition timestamps live outside component state so a remount
 *  mid-transition resumes from a negative `--d` instead of restarting. */
export function PortalTypeLabel({
  slotKey,
  segments,
  align = 'end',
  live = true,
  className,
  onTransitionStart
}: PortalTypeLabelProps) {
  const [, setTick] = useState(0)
  const slotRef = useRef<HTMLSpanElement | null>(null)
  const signature = signatureOf(segments)
  const now = nowMs()
  const existing = transitions.get(slotKey)
  let active = existing
  let startedNew = false

  if (!existing) {
    active = {
      duration: 0,
      ew: 0,
      live,
      nextSegments: segments,
      prevSegments: segments,
      revealAt: 0,
      signature,
      startedAt: -1e9,
      t0: 0,
      tw: 0
    }
    transitions.set(slotKey, active)
  } else if (existing.signature !== signature) {
    if (prefersReducedMotion() || (!live && !existing.live)) {
      active = {
        duration: 0,
        ew: 0,
        live,
        nextSegments: segments,
        prevSegments: segments,
        revealAt: 0,
        signature,
        startedAt: -1e9,
        t0: 0,
        tw: 0
      }
    } else {
      const timings = typeTransitionDuration(charCount(existing.nextSegments), charCount(segments))
      active = {
        ...timings,
        live,
        nextSegments: segments,
        prevSegments: existing.nextSegments,
        signature,
        startedAt: now
      }
      startedNew = true
    }

    transitions.set(slotKey, active)
  }

  const elapsed = Math.max(0, now - active!.startedAt)
  const remaining = active!.duration > 0 ? active!.duration - elapsed : 0
  const transitioning = remaining > 0
  const transitionStartedAt = transitioning ? active!.startedAt : null

  useEffect(() => holdSlot(slotKey), [slotKey])

  // `--d` is how far into its transition the letters' animations begin: zero for a fresh transition,
  // the elapsed time for letters remounted mid-way. It is written once, when the letters mount, and
  // kept out of the render's style: a running CSS animation keeps its start time when its delay
  // changes, so rewriting `--d` on a later re-render pushed the animation ahead by however long it
  // had already played.
  useLayoutEffect(() => {
    if (transitionStartedAt !== null) {
      slotRef.current?.style.setProperty('--d', `-${Math.floor(Math.max(0, nowMs() - transitionStartedAt))}ms`)
    }
  }, [transitionStartedAt])

  // A layout effect, so it runs before the row's own layout effects record the title's new width: the
  // row reveals from the width the title had before this label changed.
  useLayoutEffect(() => {
    if (startedNew && active && active.duration > 0) {
      onTransitionStart?.(active.revealAt)
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps -- fire once per newly started transition edge.
  }, [active?.startedAt, startedNew])

  useEffect(() => {
    if (!transitioning) {
      return
    }

    const timer = window.setTimeout(() => setTick(count => count + 1), Math.ceil(remaining) + 24)

    return () => window.clearTimeout(timer)
  }, [active?.startedAt, remaining, transitioning])

  if (!transitioning) {
    return (
      <span aria-hidden="true" className={cn('portal-type-slot', className)} data-align={align}>
        <span className="portal-type-cur">{renderSteadySegments(segments)}</span>
      </span>
    )
  }

  const style = {
    '--ew': `${active!.ew}ms`,
    '--t0': `${active!.t0}ms`,
    '--tw': `${active!.tw}ms`
  } as CSSProperties

  // Keyed by the transition, not just its position: a change that lands while one is still running
  // gets fresh nodes, because reused ones keep their CSS animations' first start times whatever
  // `--d` says. Ordinary re-renders keep the key, and so the running animation.
  const transitionKey = active!.startedAt

  return (
    <span
      aria-hidden="true"
      className={cn('portal-type-slot is-transitioning', className)}
      data-align={align}
      data-transitioning="true"
      ref={slotRef}
      style={style}
    >
      <span aria-hidden="true" className="portal-type-old" key={`old-${transitionKey}`}>
        {renderLetterSegments(active!.prevSegments, 'out')}
      </span>
      <span aria-hidden="true" className="portal-type-new" key={`new-${transitionKey}`}>
        {renderLetterSegments(segments, 'in')}
      </span>
    </span>
  )
}
