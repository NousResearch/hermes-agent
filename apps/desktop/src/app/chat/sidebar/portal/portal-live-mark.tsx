import { useMemo } from 'react'

import { useStoreSelector } from '@/lib/use-session-slice'
import { cn } from '@/lib/utils'
import {
  $sessionDotStateById,
  type CollapsedLiveSummary,
  type SessionDotState,
  summarizeLiveDotStates
} from '@/store/session-dot-state'

export type PortalGlyphState = SessionDotState | 'done' | 'failed'

const SPIN_PERIOD_MS = 1200
const ORBIT_PERIOD_MS = 2200

const EMPTY_SUMMARY: CollapsedLiveSummary = {
  dominant: null,
  needsInput: 0,
  running: 0,
  working: 0
}

function encodeSummary(summary: CollapsedLiveSummary): string {
  return summary.dominant ? `${summary.dominant}|${summary.needsInput}|${summary.working}|${summary.running}` : ''
}

function decodeSummary(encoded: string): CollapsedLiveSummary {
  if (!encoded) {
    return EMPTY_SUMMARY
  }

  const [dominant, needsInput, working, running] = encoded.split('|')

  return {
    dominant: dominant as CollapsedLiveSummary['dominant'],
    needsInput: Number(needsInput),
    running: Number(running),
    working: Number(working)
  }
}

function phaseDelay(periodMs: number): string {
  const now = typeof performance !== 'undefined' ? performance.now() : 0

  return `-${Math.floor(now % periodMs)}ms`
}

export function useCollapsedLiveSummary(
  open: boolean,
  sessions: readonly { id: string }[]
): { summary: CollapsedLiveSummary; workingAttr: 'true' | undefined } {
  const encoded = useStoreSelector($sessionDotStateById, states =>
    open ? '' : encodeSummary(summarizeLiveDotStates(sessions, states))
  )

  const summary = useMemo(() => decodeSummary(encoded), [encoded])

  return { summary, workingAttr: summary.dominant ? 'true' : undefined }
}

export function PortalStatusGlyph({ state, className }: { state: PortalGlyphState; className?: string }) {
  const spinDelay = useMemo(() => phaseDelay(SPIN_PERIOD_MS), [])
  const orbitDelay = useMemo(() => phaseDelay(ORBIT_PERIOD_MS), [])

  if (state === 'working' || state === 'stalled') {
    return (
      <svg
        aria-hidden="true"
        className={cn('portal-indicator-glyph portal-indicator-spin', className)}
        data-glyph="spinner"
        style={{ animationDelay: spinDelay }}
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
        style={{ animationDelay: orbitDelay }}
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

interface PortalRowMarkProps {
  state: SessionDotState
  slot: 'collapsed-live-status' | 'session-status'
  /** The settled dot's resolved color (override → project); the live states paint their own. */
  color?: null | string
  className?: string
}

/** The portal sidebar's leading mark for a resolved state. All glyphs are decorative
 *  (`aria-hidden="true"`); the semantic state lives in the row's accessible name. */
export function PortalRowMark({ state, slot, color, className }: PortalRowMarkProps) {
  const markClassName = cn('portal-row-mark', className)

  // A settled row draws no dot unless the user picked a session color; the empty mark keeps
  // the title inset (HADESK-443).
  if (state === 'idle') {
    return (
      <span aria-hidden="true" className={markClassName} data-slot={slot} data-state="idle">
        {color ? (
          <span>
            <span style={{ backgroundColor: color }} />
          </span>
        ) : null}
      </span>
    )
  }

  if (state === 'draft') {
    return (
      <span aria-hidden="true" className={markClassName} data-slot={slot} data-state="draft">
        <span>
          <span />
        </span>
      </span>
    )
  }

  return (
    <span aria-hidden="true" className={markClassName} data-slot={slot} data-state={state}>
      <PortalStatusGlyph state={state} />
    </span>
  )
}
