import { useStore } from '@nanostores/react'
import { useQuery } from '@tanstack/react-query'

import type { ResolvedOwner } from '@/api/client'
import { ambientResumeConnectionId, resolveResumeOwner } from '@/app/session/hooks/use-session-actions/resume-owner'
import { resolveStoredSession } from '@/app/session/hooks/use-session-actions/utils'
import { $activeGatewayProfile } from '@/store/profile'
import { $connection } from '@/store/session'
import { ambientGatewayOwnsEverySession } from '@/store/session-owner-resolution'
import { isSessionOwnerRoute } from '@/store/session-request-router'

/** The owner of a chat that no route, list row or hint names (an archived chat or a delegate child opened
 *  by id), found the way its resume finds it. Null when nothing holds the chat. */
async function lookUpChatOwner(storedId: string, ambientConnectionId: string): Promise<null | ResolvedOwner> {
  const ambientProfile = $activeGatewayProfile.get()
  const row = await resolveStoredSession(storedId)

  if (!row) {
    return ambientGatewayOwnsEverySession() ? { connectionId: null, profile: ambientProfile } : null
  }

  const { sessionOwner } = resolveResumeOwner(undefined, row, ambientConnectionId)

  return isSessionOwnerRoute(sessionOwner)
    ? { connectionId: sessionOwner.connectionId, profile: sessionOwner.targetProfile || sessionOwner.profile }
    : { connectionId: null, profile: sessionOwner?.trim() || ambientProfile }
}

/** One lookup per chat, shared by everything on screen that asks. Dropped when the chat leaves the screen:
 *  the same id can open on another machine next. */
export function useChatOwnerLookup(storedId: null | string) {
  useStore($connection)
  const ambientConnectionId = ambientResumeConnectionId()

  return useQuery({
    enabled: Boolean(storedId),
    gcTime: 0,
    networkMode: 'always',
    queryFn: () => lookUpChatOwner(storedId!, ambientConnectionId),
    queryKey: ['chat-owner', storedId, ambientConnectionId],
    retry: false,
    staleTime: Infinity
  })
}
