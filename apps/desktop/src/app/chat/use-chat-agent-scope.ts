import { useMemo } from 'react'

import type { ComposerScope } from './composer/scope'
import { useChatOwner } from './use-chat-owner'

/** The main composer's scope, with an existing chat's display owner as a matched pair. */
export function useChatAgentScope(
  sessionId: null | string,
  parentScope: ComposerScope,
  owner: { connectionId?: string; profile?: string }
): ComposerScope {
  // A tile's scope already names its owner and wins below, so skip the list scan for it.
  const displayOwner = useChatOwner(parentScope.profile ? null : sessionId)
  const connectionId = owner.connectionId ?? displayOwner.connectionId
  const profile = owner.profile ?? displayOwner.profile
  const profileOnly = !owner.connectionId && displayOwner.profileOnly

  return useMemo(() => {
    if (parentScope.profile || !sessionId || !profile) {
      return parentScope
    }

    return { ...parentScope, connectionId: connectionId || undefined, profile, profileOnly }
  }, [connectionId, parentScope, profile, profileOnly, sessionId])
}
