import type { HermesGateway } from '@/hermes'
import { resolveFreshDraftCwd } from '@/store/fresh-draft-cwd'
import { normalizeProfileKey, resolveNewChatOwnerRoute } from '@/store/profile'
import { createFolderParams } from '@/store/session'
import { ambientRequestFor } from '@/store/session-gone-latch'
import { sessionOwnerIsKnown } from '@/store/session-owner-resolution'
import {
  isSessionOwnerRoute,
  requestForSessionProfile,
  type SessionOwnerRoute,
  type SessionOwnerScope
} from '@/store/session-request-router'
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
 */
export function completionOwner(sessionId: null | string | undefined): SessionOwnerScope {
  const owner = sessionId ? knownOwnerForSession(sessionId) : undefined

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

export interface DraftPathTarget {
  owner: SessionOwnerRoute
  params: { cwd?: string; cwd_explicit?: boolean; draft: true; profile: string }
}

/** Where an unsent chat's file suggestions come from: the machine, agent and folder its Send creates
 *  the session with (`createBackendSessionForSend`), because a picked `@file:` name is read there.
 *  Null when Send has no exact route: the lookup then stays unmarked, and the gateway lists nothing. */
export function draftPathTarget(): DraftPathTarget | null {
  const owner = resolveNewChatOwnerRoute()

  return owner?.connectionId.trim()
    ? {
        owner,
        params: {
          draft: true,
          profile: owner.targetProfile || owner.profile,
          ...createFolderParams(resolveFreshDraftCwd())
        }
      }
    : null
}

/** Cache-key fragment for everything that decides an unsent chat's listing. */
export const draftPathKey = ({ owner, params }: DraftPathTarget): string =>
  `${completionOwnerKey(owner)}|${params.profile}|${params.cwd ?? ''}|draft:${params.cwd_explicit ?? ''}`

/** `complete.path` for an unsent chat. A backend predating `draft` refuses the new fields and is asked
 *  again without them, except for a folder picked for a named agent: lacking `cwd_explicit`, that
 *  backend may list the agent's own folder, and Send would read a different file of the same name. */
export async function requestDraftPaths<T>(gateway: HermesGateway, draft: DraftPathTarget, word: string): Promise<T> {
  const { cwd, cwd_explicit: picked, profile } = draft.params

  try {
    return await requestCompletion<T>(gateway, draft.owner, 'complete.path', { word, ...draft.params })
  } catch (error) {
    const refused = /invalid[ _]params/i.test(error instanceof Error ? error.message : String(error))

    if (!refused || (picked && normalizeProfileKey(profile) !== 'default')) {
      throw error
    }

    return requestCompletion<T>(gateway, draft.owner, 'complete.path', { word, profile, ...(cwd && { cwd }) })
  }
}
