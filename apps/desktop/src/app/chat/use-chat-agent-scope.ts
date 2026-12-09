import { useMemo } from 'react'

import { useStoreSelector } from '@/lib/use-session-slice'
import { $sessionOwnerHintsVersion, getSessionOwnerHints } from '@/store/session'

import type { ComposerScope } from './composer/scope'
import { useChatOwner } from './use-chat-owner'

/** The main composer's scope, with a stored chat or pinned draft owner as a matched pair. */
export function useChatAgentScope(
  sessionId: null | string,
  parentScope: ComposerScope,
  owner: { connectionId?: string; listedProfile?: string; profile?: string }
): ComposerScope {
  // A tile's scope already names its owner and wins below, so skip the list scan for it.
  const displayOwner = useChatOwner(parentScope.profile ? null : sessionId)
  const useDraftOwner = !sessionId && parentScope.target === 'main' && !parentScope.connectionId
  const draftConnection = useDraftOwner ? displayOwner.connectionId : undefined
  const draftProfile = useDraftOwner ? displayOwner.profile : undefined
  const connectionId = owner.connectionId ?? displayOwner.connectionId
  const profile = owner.profile ?? displayOwner.profile
  // An optimistic row proves its backend target, not its listed alias. Only
  // reuse an exact, unambiguous hint for the same connection and target.
  const rowAlias = useStoreSelector($sessionOwnerHintsVersion, () => {
    if (
      !sessionId ||
      parentScope.profile ||
      owner.connectionId ||
      !connectionId ||
      !profile ||
      connectionId !== displayOwner.row?.connection_id
    ) {
      return undefined
    }

    const matches = getSessionOwnerHints(sessionId).filter(
      hint => hint.connectionId === connectionId && (hint.targetProfile || hint.profile) === profile
    )

    return matches.length === 1 ? matches[0].profile : undefined
  })
  const listedProfile = owner.listedProfile ?? rowAlias

  return useMemo(() => {
    if (parentScope.profile) {
      return parentScope
    }

    if (!sessionId) {
      return draftConnection && draftProfile
        ? { ...parentScope, agentNameOwner: { connectionId: draftConnection, profile: draftProfile } }
        : parentScope
    }

    return profile
      ? {
          ...parentScope,
          connectionId: connectionId || undefined,
          profile,
          ...(connectionId && listedProfile && listedProfile !== profile
            ? { agentNameOwner: { connectionId, profile: listedProfile } }
            : {})
        }
      : parentScope
  }, [connectionId, draftConnection, draftProfile, listedProfile, parentScope, profile, sessionId])
}
