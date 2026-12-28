import type { HermesGateway } from '@/hermes'
import type { FocusedAgentOwner } from '@/store/focused-agent'
import { ambientRequestFor } from '@/store/session-gone-latch'
import { sessionOwnerIsKnown } from '@/store/session-owner-resolution'
import { isSessionOwnerRoute, requestForSessionProfile, type SessionOwnerScope } from '@/store/session-request-router'
import { knownOwnerForSession } from '@/store/session-states'

/**
 * Where a composer completion RPC (`commands.catalog`, `complete.slash`,
 * `complete.path`) for `sessionId` goes: the session's OWNER, never the
 * window's ambient socket. On a multiplexed local gateway the ambient socket's
 * authority is the launch profile's, which refuses another profile's
 * `session_id` as not_found — so a non-primary-profile window's palette said
 * "No matches" for every `/` and `@` (#141583). Resolved at call time, like
 * every session-scoped RPC (requestForSessionProfile).
 *
 * Completions are advisory: an owner nothing can name yet (a runtime whose
 * row/hint has not landed) rides the ambient socket instead of failing
 * closed — the worst case is the same empty list the user would see anyway.
 *
 * An unsent chat has no session: `draft`, the agent its Send goes to, answers instead.
 */
export function completionOwner(
  sessionId: null | string | undefined,
  draft?: FocusedAgentOwner | null
): SessionOwnerScope {
  if (!sessionId) {
    return draft?.connectionId ? draft : undefined
  }

  const owner = knownOwnerForSession(sessionId)

  return sessionOwnerIsKnown(owner) ? owner : undefined
}

/** Cache-key fragment naming the backend that answered, so a result cached
 *  from one owner (or the ambient socket) is never served for another. */
export function completionOwnerKey(owner: SessionOwnerScope): string {
  if (isSessionOwnerRoute(owner)) {
    return `${owner.connectionId}::${owner.targetProfile ?? owner.profile}`
  }

  return owner ? `profile:${owner}` : 'ambient'
}

export function requestCompletion<T>(
  gateway: HermesGateway,
  owner: SessionOwnerScope,
  method: string,
  params: Record<string, unknown>,
  { onServed }: { onServed?: (gateway: HermesGateway) => void } = {}
): Promise<T> {
  const ambient = ambientRequestFor(gateway)
  const reportAmbient = async <R>(...args: Parameters<typeof ambient>) => {
    const result = await ambient<R>(...args)
    onServed?.(gateway)
    return result
  }

  return onServed
    ? requestForSessionProfile<T>(owner, reportAmbient, method, params, undefined, undefined, { onServed })
    : requestForSessionProfile<T>(owner, ambient, method, params)
}
