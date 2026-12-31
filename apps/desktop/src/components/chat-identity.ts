import { useStore } from '@nanostores/react'
import { useMemo } from 'react'

import { useSessionView } from '@/app/chat/session-view'
import { useChatHeaderIdentity } from '@/components/chat-header-identity-slot'
import { chatAgentCount, resolveChatAgent } from '@/lib/chat-agent-identity'
import type { ChatHeaderIdentity } from '@/lib/chat-header-identity'
import { NEW_SESSION_TITLE, sessionTitle } from '@/lib/chat-runtime'
import { $activeConnectionId } from '@/store/connections'
import { $fleetRoster } from '@/store/fleet-roster'
import { $profiles } from '@/store/profile'
import { $sessions, sessionMatchesStoredId } from '@/store/session'
import { $botChatScopes } from '@/store/session-states'

/** Who this chat belongs to: the plugin that owns it (a bot chat) answers first, then core for a
 *  listed chat. `identity` is what the header shows, so core's answer waits for a second agent;
 *  `agentName` is the owner's name either way. */
export function useChatIdentity({ sessionId, title }: { sessionId?: string; title?: string } = {}) {
  const view = useSessionView()
  const storedId = useStore(view.$storedId)
  const runtimeId = useStore(view.$runtimeId)
  const profiles = useStore($profiles)
  const roster = useStore($fleetRoster)
  const sessions = useStore($sessions)
  const activeConnectionId = useStore($activeConnectionId)
  const botChatScopes = useStore($botChatScopes)
  const resolvedId = sessionId || storedId || runtimeId || ''
  const row = resolvedId ? sessions.find(session => sessionMatchesStoredId(session, resolvedId)) : undefined
  const scopedTitle = botChatScopes[resolvedId]?.workspaceTabTitle
  const resolvedTitle = title || (row ? sessionTitle(row) : scopedTitle || NEW_SESSION_TITLE)
  const contributed = useChatHeaderIdentity({ sessionId: resolvedId, title: resolvedTitle })

  const core = useMemo<ChatHeaderIdentity | null>(() => {
    const agent = resolveChatAgent({ activeConnectionId, profiles, roster, sessionId: resolvedId, sessions })

    return agent ? { connectionId: agent.connectionId ?? undefined, profile: agent.profile, title: agent.title } : null
  }, [activeConnectionId, profiles, resolvedId, roster, sessions])

  return {
    agentName: (contributed ?? core)?.title,
    identity: contributed ?? (chatAgentCount(profiles, roster) > 1 ? core : null),
    sessionId: resolvedId
  }
}
