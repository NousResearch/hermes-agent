import { mainChatOccupied } from '@/app/open-session'
import { setWorkspaceScope } from '@/components/pane-shell/workspace-scope'
import type { SessionInfo } from '@/hermes'
import { $showsAdvancedChrome } from '@/store/interface-mode'
import { clearPendingPortalProjectNewChat } from '@/store/portal-projects'
import { type AgentProfileRoute, newSessionInAgent, newSessionInProfile } from '@/store/profile'
import { $activeSessionId, $selectedStoredSessionId } from '@/store/session'

import { agentKey, sessionAgentKey, type SimplifiedAgent } from './use-simplified-agents'

/** Whether a New-chat entry point stacks its fresh draft as a tab instead of taking the main
 *  chat: a ⌘/⌃-modified click always stacks, and a plain click stacks once main already holds a
 *  chat — classic's workspace "+" rule (HADESK-437). Simple mode keeps its single-chat promise on
 *  plain clicks (its tab strip is hidden), so only a modifier may stack there. */
export function newChatOpensNewTab(event?: null | { ctrlKey?: boolean; metaKey?: boolean }): boolean {
  return (
    Boolean(event?.metaKey || event?.ctrlKey) ||
    ($showsAdvancedChrome.get() && mainChatOccupied($activeSessionId.get(), $selectedStoredSessionId.get()))
  )
}

export function startSimplifiedAgentSession(
  agent: Pick<SimplifiedAgent, 'connectionId' | 'profile' | 'targetProfile'>,
  options?: { preservePendingProject?: boolean; starter?: string }
): void {
  if (!options?.preservePendingProject) {
    clearPendingPortalProjectNewChat()
  }

  setWorkspaceScope('sessions')

  const starter: [] | [string] = options?.starter === undefined ? [] : [options.starter]

  if (agent.connectionId) {
    newSessionInAgent(
      {
        connectionId: agent.connectionId,
        profile: agent.profile,
        ...(agent.targetProfile ? { targetProfile: agent.targetProfile } : {})
      },
      ...starter
    )
  } else {
    newSessionInProfile(agent.profile, ...starter)
  }
}

/** The owner a split-opened new chat gets: the agent the New chat button would start (`openNewSessionTile`
 *  options). No agent leaves the tile on its ordinary new-chat owner. */
export function newSessionSplitTarget(
  agent: Pick<SimplifiedAgent, 'connectionId' | 'profile' | 'targetProfile'> | undefined
): { profile?: string; route?: AgentProfileRoute | null } {
  if (!agent) {
    return {}
  }

  if (!agent.connectionId) {
    return { profile: agent.profile, route: null }
  }

  return {
    profile: agent.profile,
    route: {
      connectionId: agent.connectionId,
      profile: agent.profile,
      ...(agent.targetProfile ? { targetProfile: agent.targetProfile } : {})
    }
  }
}

/** Rank the current agent (`active`, an `agentKey`) first, then frequency weighted by recency in
 *  available chat history. A chat with no machine is `owner`'s, as the sidebar files it. */
export function rankNewSessionAgents(
  agents: SimplifiedAgent[],
  sessions: SessionInfo[],
  owner: string | null,
  active: string,
  now = Date.now() / 1000
): SimplifiedAgent[] {
  const scores = new Map<string, number>()

  for (const session of sessions) {
    const key = sessionAgentKey(session, owner)
    const ageWeeks = Math.max(0, now - (session.last_active ?? session.started_at)) / (7 * 86400)
    scores.set(key, (scores.get(key) ?? 0) + 1 / (1 + ageWeeks))
  }

  const score = (agent: SimplifiedAgent) => scores.get(agentKey(agent)) ?? 0

  return [...agents].sort(
    (a, b) =>
      Number(agentKey(b) === active) - Number(agentKey(a) === active) ||
      score(b) - score(a) ||
      a.label.localeCompare(b.label) ||
      a.id.localeCompare(b.id)
  )
}
