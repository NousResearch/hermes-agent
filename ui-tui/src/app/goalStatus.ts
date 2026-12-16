import type { GoalSnapshot } from '@hermes/shared/gateway-events'
import { useStore } from '@nanostores/react'
import { atom } from 'nanostores'

import { $uiState } from './uiStore.js'

// The session's standing /goal, as `session.control.read` / `session.control.update` report it.
// Session-local presentation only; `/goal` itself stays the control surface.

export const $goalSnapshot = atom<{ goal: GoalSnapshot | null; sid: string | null }>({ goal: null, sid: null })

export function applyGoalSnapshot(sid: string | null, goal: GoalSnapshot | null = null) {
  const previous = $goalSnapshot.get()

  if (previous.sid !== sid || JSON.stringify(previous.goal) !== JSON.stringify(goal)) {
    $goalSnapshot.set({ goal, sid })
  }
}

// Mirror `hermes_cli/goals/manager.py::GOAL_RESUME_HINT` / `BUDGET_PAUSE_PREFIX` / `NEEDS_USER_PAUSE_PREFIX` / `NEEDS_USER_HINT`.
const GOAL_RESUME_HINT = '/goal resume to continue'
const BUDGET_PAUSE_PREFIX = 'turn budget exhausted'
const NEEDS_USER_PAUSE_PREFIX = 'waiting on you: '
const NEEDS_USER_HINT = 'waiting on you — resumes when you reply that it is done, or /goal resume'

export interface GoalLine {
  detail: string
  glyph: string
  label: string
  title: string
}

const clock = (epochSeconds: number) =>
  new Date(epochSeconds * 1000).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })

const count = (n: number, noun: string) => (n ? `${n} ${noun}${n === 1 ? '' : 's'}` : '')

/** `⊙ goal · 3/20 turns · 2 subgoals · <title>` for an active goal, `⏳ goal parked` / `⏸ goal paused` with the
 * reason while held, `null` once it is done or cleared (the transcript carries the verdict). */
export function goalLine(goal: GoalSnapshot | null): GoalLine | null {
  if (!goal || (goal.status !== 'active' && goal.status !== 'paused')) {
    return null
  }

  // Subgoals and gates as the CLI dock counts them: a tool adding criteria mid-turn shows up here.
  const turns = [
    `${goal.turns_used}/${goal.max_turns} turns`,
    count(goal.subgoals.length, 'subgoal'),
    count(goal.gates.length, 'gate')
  ]
    .filter(Boolean)
    .join(' · ')

  const barrier = goal.status === 'active' ? goal.wait_barrier : null

  if (barrier) {
    const until = barrier.type === 'until' ? `until ${clock(barrier.until_at)}` : `on ${barrier.type} ${barrier.target}`
    const reason = barrier.reason ? ` · ${barrier.reason}` : ''

    return { detail: `${until}${reason} · ${turns}`, glyph: '⏳', label: 'goal parked', title: goal.title }
  }

  if (goal.status === 'paused') {
    const pausedReason = goal.paused_reason ?? ''

    // Waiting on the user: their reply is checked against the blocker and resumes the goal.
    if (pausedReason.startsWith(NEEDS_USER_PAUSE_PREFIX)) {
      const blocker = pausedReason.slice(NEEDS_USER_PAUSE_PREFIX.length)

      return {
        detail: `${NEEDS_USER_HINT} · ${blocker} · ${turns}`,
        glyph: '⏸',
        label: 'goal waiting on you',
        title: goal.title
      }
    }

    // Nothing else restarts this pause: the way out leads, ahead of a long (truncated) judge reason.
    const reason = pausedReason ? `${pausedReason} · ` : ''
    const hint = pausedReason.startsWith(BUDGET_PAUSE_PREFIX)
      ? `/goal continue for ${goal.max_turns} more turns`
      : GOAL_RESUME_HINT

    return { detail: `${hint} · ${reason}${turns}`, glyph: '⏸', label: 'goal paused', title: goal.title }
  }

  return { detail: turns, glyph: '⊙', label: 'goal', title: goal.title }
}

export function useGoalLine(): GoalLine | null {
  const snapshot = useStore($goalSnapshot)
  const { sid } = useStore($uiState)

  return snapshot.sid === sid ? goalLine(snapshot.goal) : null
}
