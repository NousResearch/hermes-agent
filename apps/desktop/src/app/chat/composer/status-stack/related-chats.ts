import type { GoalsRelatedResult, LinkedChatRow, RelatedGoalRow } from '@hermes/shared'

import { isMissingRpcMethod } from '@/lib/gateway-rpc'
import { $gateway } from '@/store/gateway'
import { ambientRequestFor } from '@/store/session-gone-latch'
import { isSessionOwnerRoute, type SessionOwnerRoute } from '@/store/session-request-router'
import { knownOwnerForSession, requestForOwnedSession } from '@/store/session-states'

export type RelatedGoal = RelatedGoalRow
export type RelatedChat = LinkedChatRow

/** Tracked goals linking this stored chat, from the owning profile's `goals.related`. Null when no
 *  gateway is connected; a backend without the method reads as no goals (nothing to show). */
export async function fetchRelatedGoals(storedSessionId: string): Promise<null | RelatedGoal[]> {
  const gateway = $gateway.get()

  if (!gateway || !storedSessionId) {
    return null
  }

  try {
    const result = await requestForOwnedSession<GoalsRelatedResult>(
      storedSessionId,
      ambientRequestFor(gateway),
      'goals.related',
      { session_id: storedSessionId }
    )

    return Array.isArray(result?.goals) ? result.goals : []
  } catch (error) {
    if (isMissingRpcMethod(error)) {
      return []
    }

    throw error
  }
}

/** A goal is worth a section only when it links at least one chat besides this one. */
export function goalsWithOtherChats(goals: RelatedGoal[]): RelatedGoal[] {
  return goals.filter(goal => goal.chats.some(chat => !chat.current))
}

/** The owner a related chat opens under: the source chat's captured owner route, unchanged. Every
 *  link came from that owner's own `goals.related`, and a remote alias (`profile` vs `targetProfile`)
 *  must survive so an already-open tab of the chat is the same owner. Nothing is looked up by title. */
export function relatedChatOwnerRoute(fromStoredSessionId: string): SessionOwnerRoute | undefined {
  const owner = knownOwnerForSession(fromStoredSessionId)

  return isSessionOwnerRoute(owner) ? owner : undefined
}
