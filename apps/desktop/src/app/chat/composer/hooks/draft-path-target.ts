import type { HermesGateway } from '@/hermes'
import { resolveFreshDraftCwd } from '@/store/fresh-draft-cwd'
import { normalizeProfileKey, resolveNewChatOwnerRoute } from '@/store/profile'
import { createFolderParams } from '@/store/session'
import type { SessionOwnerRoute } from '@/store/session-request-router'

import { completionOwnerKey, requestCompletion } from './completion-route'

// Kept apart from completion-route: resolving an unsent chat's folder pulls in the projects store,
// which every slash and prompt-history consumer of completion-route would otherwise load too.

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
