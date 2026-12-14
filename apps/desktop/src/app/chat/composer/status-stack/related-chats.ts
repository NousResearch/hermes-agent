import type { GoalsRelatedResult, LinkedChatRow, RelatedGoalRow } from '@hermes/shared'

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
    if (isMethodMissing(error)) {
      return []
    }

    throw error
  }
}

/** A goal is worth a section only when it links at least one chat besides this one. */
export function goalsWithOtherChats(goals: RelatedGoal[]): RelatedGoal[] {
  return goals.filter(goal => goal.chats.some(chat => !chat.current))
}

/** The owner a related chat opens under: the link's own profile on the connection that served it.
 *  The chat is addressed by that exact id; nothing is looked up by title. */
export function relatedChatOwnerRoute(
  fromStoredSessionId: string,
  chat: Pick<RelatedChat, 'profile'>
): SessionOwnerRoute | undefined {
  const owner = knownOwnerForSession(fromStoredSessionId)

  return isSessionOwnerRoute(owner) ? { ...owner, profile: chat.profile, targetProfile: chat.profile } : undefined
}

function isMethodMissing(error: unknown): boolean {
  const message = error instanceof Error ? error.message : String(error ?? '')

  return /method not found|method-not-found|-32601/i.test(message)
}
