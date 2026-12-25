import { useStore } from '@nanostores/react'
import { useMemo } from 'react'

import { useStoreSelector } from '@/lib/use-session-slice'
import { $primaryGatewayRoute } from '@/store/gateway-primary-route'
import { isSessionOwnerRoute, type SessionOwnerScope } from '@/store/session-request-router'
import { $sessionStates } from '@/store/session-states'

import type { ComposerScope } from './composer/scope'
import { useChatOwner } from './use-chat-owner'

/** The owner this open chat was resumed (or created) with, kept beside its runtime. It names a chat no list
 *  or hint does (archived, a delegate child), and a later focus on another machine cannot change it. */
export function useResumedChatOwner(runtimeId: null | string, storedId: null | string): SessionOwnerScope {
  return useStoreSelector($sessionStates, states => {
    const state = runtimeId ? states[runtimeId] : undefined

    // Mid-switch the previous chat's runtime can still be bound.
    return storedId && state?.storedSessionId === storedId ? state.owner : undefined
  })
}

/** The main composer's scope, with an existing chat's display owner as a matched pair. */
export function useChatAgentScope(
  sessionId: null | string,
  parentScope: ComposerScope,
  owner: { connectionId?: string; profile?: string },
  resumedOwner?: SessionOwnerScope
): ComposerScope {
  // A tile's scope already names its owner and wins below, so skip the list scan for it.
  const displayOwner = useChatOwner(parentScope.profile ? null : sessionId)
  const primaryConnectionId = useStore($primaryGatewayRoute).connectionId
  const resumedRoute = isSessionOwnerRoute(resumedOwner) ? resumedOwner : undefined
  const resumedProfile = resumedRoute ? resumedRoute.targetProfile || resumedRoute.profile : resumedOwner

  const resumed =
    typeof resumedProfile === 'string' && resumedProfile.trim()
      ? { connectionId: resumedRoute?.connectionId ?? primaryConnectionId, profile: resumedProfile.trim() }
      : undefined

  const connectionId = resumed ? resumed.connectionId : (owner.connectionId ?? displayOwner.connectionId)
  const profile = resumed ? resumed.profile : (owner.profile ?? displayOwner.profile)
  const profileOnly = resumed ? !resumedRoute : !owner.connectionId && displayOwner.profileOnly
  const keepsParent = Boolean(parentScope.profile) && !resumed

  return useMemo(() => {
    if (keepsParent || !sessionId || !profile) {
      return parentScope
    }

    return { ...parentScope, connectionId: connectionId || undefined, profile, profileOnly }
  }, [connectionId, keepsParent, parentScope, profile, profileOnly, sessionId])
}
