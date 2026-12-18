import type { GoalBriefingsRow, GoalsBriefingsResult, GoalsBriefOpenResult } from '@hermes/shared'

import { isMissingRpcMethod } from '@/lib/gateway-rpc'
import { $gateway } from '@/store/gateway'
import { ambientRequestFor } from '@/store/session-gone-latch'
import { requestForOwnedSession } from '@/store/session-states'

export type GoalBriefings = GoalBriefingsRow
export type OpenedBriefing = GoalsBriefOpenResult

/** Linked reports of each tracked goal linking this stored chat, from the owning profile's
 *  `goals.briefings`. Null when no gateway is connected; a backend without the method (or without
 *  goal briefings at all) reads as none, so nothing shows. */
export async function fetchGoalBriefings(storedSessionId: string): Promise<GoalBriefings[] | null> {
  const gateway = $gateway.get()

  if (!gateway || !storedSessionId) {
    return null
  }

  try {
    const result = await requestForOwnedSession<GoalsBriefingsResult>(
      storedSessionId,
      ambientRequestFor(gateway),
      'goals.briefings',
      { session_id: storedSessionId }
    )

    return Array.isArray(result?.goals) ? result.goals.filter(goal => goal.briefings.length > 0) : []
  } catch (error) {
    if (isMissingRpcMethod(error)) {
      return []
    }

    throw error
  }
}

/** Open one briefing: `preferred` first, else the backend's next readable report. The backend marks
 *  only the report it actually read, after the read; a failure (no access) rejects and marks none. */
export async function openGoalBriefing(
  storedSessionId: string,
  goalId: string,
  preferred: null | string
): Promise<OpenedBriefing> {
  const gateway = $gateway.get()

  if (!gateway) {
    throw new Error('offline')
  }

  return requestForOwnedSession<OpenedBriefing>(storedSessionId, ambientRequestFor(gateway), 'goals.brief.open', {
    goal_id: goalId,
    session_id: storedSessionId,
    ...(preferred ? { preferred } : {})
  })
}
