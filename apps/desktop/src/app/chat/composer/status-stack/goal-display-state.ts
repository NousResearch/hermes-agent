import type { SessionControlGoal } from '@/store/session-control'

export type GoalDisplayState = 'active' | 'blocked' | 'done' | 'paused' | 'waiting'

/** The goal's CURRENT lifecycle state for the composer badge. `last_verdict` is history: `/goal
 * resume` keeps the judge's last verdict, so a resumed goal still carries `blocked`. Blocked shows
 * only while that verdict is what holds the goal, i.e. the goal is paused. */
export function goalDisplayState(goal: SessionControlGoal): GoalDisplayState {
  if (goal.wait_barrier) {
    return 'waiting'
  }

  if (goal.status === 'paused') {
    return goal.last_verdict === 'blocked' ? 'blocked' : 'paused'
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
