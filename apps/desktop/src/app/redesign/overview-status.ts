import { useEffect, useState } from 'react'

/** The seven things the Overview status line can say about the current chat's agent (Figma M6). */
export type OverviewStatus =
  | 'background'
  | 'needs-you'
  | 'offline'
  | 'ready'
  | 'still-working'
  | 'thinking'
  | 'working'

/** Sentence-case labels, in the order the design names the states. */
export const OVERVIEW_STATUS_LABELS: Record<OverviewStatus, string> = {
  background: 'Running in background',
  'needs-you': 'Needs you',
  offline: 'Offline',
  ready: 'Ready',
  'still-working': 'Still working',
  thinking: 'Thinking',
  working: 'Working'
}

/** The strict precedence from M6: the first state whose condition holds wins. */
export const OVERVIEW_STATUS_PRIORITY: readonly OverviewStatus[] = [
  'offline',
  'needs-you',
  'working',
  'thinking',
  'still-working',
  'background',
  'ready'
]

/** Thinking stays up this long from the moment it appeared, so a fast reply never flickers. */
export const THINKING_HOLD_MS = 400

export interface OverviewStatusInputs {
  reachable: boolean
  needsInput: boolean
  working: boolean
  thinking: boolean
  stalled: boolean
  background: boolean
}

/** The one status the line shows for a set of live signals, by M6's strict priority. */
export function overviewStatus(raw: OverviewStatusInputs): OverviewStatus {
  if (!raw.reachable) {
    return 'offline'
  }

  if (raw.needsInput) {
    return 'needs-you'
  }

  if (raw.working) {
    return 'working'
  }

  if (raw.thinking) {
    return 'thinking'
  }

  if (raw.stalled) {
    return 'still-working'
  }

  if (raw.background) {
    return 'background'
  }

  return 'ready'
}

interface HeldStatus {
  shown: OverviewStatus
  /** When Thinking first appeared; only its minimum display window is left. */
  shownAt: number
}

/**
 * The status line's debounced view: Thinking stays up for at least {@link THINKING_HOLD_MS} from
 * when it appeared, so "Thinking → Working" (or straight back to Ready) never flashes. Every other
 * transition is immediate, and an incoming Thinking change always wins over an older hold.
 */
export function useDebouncedOverviewStatus(raw: OverviewStatusInputs): OverviewStatus {
  const next = overviewStatus(raw)
  const [held, setHeld] = useState<HeldStatus>(() => ({ shown: next, shownAt: Date.now() }))

  useEffect(() => {
    if (next === held.shown) {
      return
    }

    if (next === 'thinking' || held.shown !== 'thinking') {
      setHeld({ shown: next, shownAt: Date.now() })

      return
    }

    const remaining = held.shownAt + THINKING_HOLD_MS - Date.now()

    if (remaining <= 0) {
      setHeld({ shown: next, shownAt: Date.now() })

      return
    }

    // Counting from when Thinking appeared (not from now) keeps its total display exactly as
    // long as promised even when the incoming state changes again while the timer is pending.
    const timer = window.setTimeout(() => setHeld({ shown: next, shownAt: Date.now() }), remaining)

    return () => window.clearTimeout(timer)
  }, [held, next])

  return held.shown
}
