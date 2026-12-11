import type { SessionControlGoal } from '@/store/session-control'

export type GoalDisplayState = 'active' | 'blocked' | 'done' | 'paused' | 'waiting'

// `hermes_cli/goals.py::GoalManager.evaluate_after_turn` blocked branch: the judge's own pause.
const JUDGE_BLOCKED_PAUSE_PREFIX = 'judged unachievable'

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
    const judgeBlocked =
      goal.last_verdict === 'blocked' && Boolean(goal.paused_reason?.startsWith(JUDGE_BLOCKED_PAUSE_PREFIX))

    return judgeBlocked ? 'blocked' : 'paused'
  }

  return goal.status === 'done' ? 'done' : 'active'
}

export const GOAL_STATE_ICON_CLASS: Record<GoalDisplayState, string> = {
  active: 'text-ds-success',
  blocked: 'text-ds-danger',
  done: 'text-muted-foreground/70',
  paused: 'text-ds-warning',
  waiting: 'text-ds-warning'
}
