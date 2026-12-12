import type { SessionControlGoal } from '@/store/session-control'

export type GoalDisplayState = 'active' | 'blocked' | 'done' | 'needsYou' | 'paused' | 'waiting'

// `hermes_cli/goals/manager.py::UNACHIEVABLE_PAUSE_PREFIX` / `NEEDS_USER_PAUSE_PREFIX`: the judge's own pauses.
const JUDGE_BLOCKED_PAUSE_PREFIX = 'judged unachievable'
const NEEDS_USER_PAUSE_PREFIX = 'waiting on you:'

/** The goal's CURRENT lifecycle state for the composer badge. `last_verdict` is history: `/goal
 * resume` keeps the judge's last verdict, and `/goal pause` (or a gate/compression pause) after
 * that resume keeps it too. Blocked shows only while the judge's blocked pause is what holds the
 * goal, so it keys on the pause cause, not the verdict alone. The cause rides in `paused_reason`
 * because the Desktop snapshot parser rejects unknown fields, so a new field would blank the goal
 * row on an older Desktop talking to a newer backend. */
export function goalDisplayState(goal: SessionControlGoal): GoalDisplayState {
  if (goal.wait_barrier) {
    return 'waiting'
  }

  if (goal.status === 'paused') {
    // Waiting on the user: their next reply is checked against the blocker and resumes the goal.
    if (goal.paused_reason?.startsWith(NEEDS_USER_PAUSE_PREFIX)) {
      return 'needsYou'
    }

    const judgeBlocked =
      goal.last_verdict === 'blocked' && Boolean(goal.paused_reason?.startsWith(JUDGE_BLOCKED_PAUSE_PREFIX))

    return judgeBlocked ? 'blocked' : 'paused'
  }

  return goal.status === 'done' ? 'done' : 'active'
}

/** The actions a state offers: blocked and waiting-on-you goals are paused ones (resume, clear). */
export function goalActionState(state: GoalDisplayState): Exclude<GoalDisplayState, 'blocked' | 'needsYou'> {
  return state === 'blocked' || state === 'needsYou' ? 'paused' : state
}

/** `statusStack` copy key for each state's badge label. */
export const GOAL_STATE_LABEL_KEY = {
  active: 'goalActive',
  blocked: 'goalBlocked',
  done: 'goalDone',
  needsYou: 'goalNeedsYou',
  paused: 'goalPaused',
  waiting: 'goalWaiting'
} as const satisfies Record<GoalDisplayState, string>

export const GOAL_STATE_ICON_CLASS: Record<GoalDisplayState, string> = {
  active: 'text-ds-success',
  blocked: 'text-ds-danger',
  done: 'text-muted-foreground/70',
  needsYou: 'text-ds-warning',
  paused: 'text-ds-warning',
  waiting: 'text-ds-warning'
}
