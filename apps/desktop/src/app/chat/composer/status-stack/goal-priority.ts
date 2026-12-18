import { type GoalsRankResult, JsonRpcGatewayError, type RankedGoalRow } from '@hermes/shared'

import { $gateway } from '@/store/gateway'
import { ambientRequestFor } from '@/store/session-gone-latch'
import { requestForOwnedSession } from '@/store/session-states'

export type RankView = GoalsRankResult
export type RankedGoal = RankedGoalRow

/** `goals.rank.move` refused a stale `expect_order`; its error data is the fresh group. */
export const RANK_CONFLICT = 4090

function request(storedSessionId: string, method: string, params: Record<string, unknown>): Promise<RankView> {
  const gateway = $gateway.get()

  if (!gateway) {
    return Promise.reject(new Error('gateway offline'))
  }

  // Routed like `goals.related`: the tracker lives in the profile that owns this chat.
  return requestForOwnedSession<RankView>(storedSessionId, ambientRequestFor(gateway), method, params)
}

export function readRank(storedSessionId: string, goalId: string): Promise<RankView> {
  return request(storedSessionId, 'goals.rank.read', { goal_id: goalId })
}

export function moveRank(
  storedSessionId: string,
  goalId: string,
  position: number,
  expectOrder: string[]
): Promise<RankView> {
  return request(storedSessionId, 'goals.rank.move', { expect_order: expectOrder, goal_id: goalId, position })
}

/** The fresh group a stale move came back with, or null for any other failure. */
export function conflictView(error: unknown): null | RankView {
  if (!(error instanceof JsonRpcGatewayError) || error.code !== RANK_CONFLICT) {
    return null
  }

  const data = error.data as RankView | undefined

  return Array.isArray(data?.goals) ? data : null
}

export const visibleGoals = (view: RankView): RankedGoal[] => view.goals.filter(goal => goal.status !== 'retired')

/** Optimistic move of a visible goal to visible slot `to`. Retired siblings keep their slots (the
 *  store ranks them too), so `position` is the goal's index in the whole new sibling order. */
export function moveVisible(view: RankView, id: string, to: number): { next: RankView; position: number } | null {
  const shown = visibleGoals(view)
  const from = shown.findIndex(goal => goal.id === id)
  const target = Math.max(0, Math.min(to, shown.length - 1))

  if (from < 0 || from === target) {
    return null
  }

  const reordered = [...shown]
  const [moving] = reordered.splice(from, 1)
  reordered.splice(target, 0, moving)

  let slot = 0
  const goals = view.goals.map(goal => (goal.status === 'retired' ? goal : reordered[slot++]))

  return { next: { ...view, goals }, position: goals.findIndex(goal => goal.id === id) }
}

/** Put `ids` back in order over the rows held NOW: a rollback restores the order only, never the
 *  titles it saw before the move (a rename that arrived meanwhile stays). */
export function withOrder(view: RankView, ids: string[]): RankView {
  const byId = new Map(view.goals.map(goal => [goal.id, goal]))
  const goals = ids.flatMap(id => byId.get(id) ?? [])

  return { ...view, goals: [...goals, ...view.goals.filter(goal => !ids.includes(goal.id))] }
}
