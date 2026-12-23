import { requestComposerFocus } from '@/app/chat/composer/focus'
import { mainChatOccupied } from '@/app/open-session'
import { setWorkspaceScope } from '@/components/pane-shell/workspace-scope'
import type { SessionInfo } from '@/hermes'
import { supportsBrowserDraftUrl } from '@/lib/browser-session-url'
import { $hermesStarting } from '@/store/boot'
import { activeGatewayConnectionId } from '@/store/gateway'
import { $showsAdvancedChrome } from '@/store/interface-mode'
import { armPortalProjectNewChat, clearPendingPortalProjectNewChat, type PortalProject } from '@/store/portal-projects'
import { type AgentProfileRoute, newSessionInAgent, newSessionInProfile } from '@/store/profile'
import { requestStartWorkSession } from '@/store/projects'
import { $activeSessionId, $selectedStoredSessionId } from '@/store/session'
import { noteUserSessionOpen } from '@/store/session-open-intent'

import type { NewSessionSplitHandler } from '../new-session-drag'

import { agentKey, agentOwner, sessionAgentKey, type SimplifiedAgent } from './use-simplified-agents'

/** Whether a New-chat entry point stacks its fresh draft as a tab instead of taking the main
 *  chat: a ⌘/⌃-modified click always stacks, and a plain click stacks once main already holds a
 *  chat — classic's workspace "+" rule (HADESK-437). Simple mode keeps its single-chat promise on
 *  plain clicks (its tab strip is hidden), so only a modifier may stack there. While Hermes is
 *  still starting nothing can create that tab, and main holds only a saved copy: a click takes main. */
export function newChatOpensNewTab(event?: null | { ctrlKey?: boolean; metaKey?: boolean }): boolean {
  return (
    Boolean(event?.metaKey || event?.ctrlKey) ||
    ($showsAdvancedChrome.get() &&
      !$hermesStarting.get() &&
      mainChatOccupied($activeSessionId.get(), $selectedStoredSessionId.get()))
  )
}

/** The sidebar New chat button and its agent picker (#166424): {@link newChatOpensNewTab}, except in a
 *  Webapp tab whose address bar names the main chat (`?profile=…#/`, HADESK-647). There a plain
 *  click is navigation: it takes main, so the URL, a reload and the fresh chat's welcome follow the
 *  new chat instead of a tab the address bar cannot name. A ⌘/⌃-click still stacks a tab there. */
export function sidebarNewChatOpensNewTab(event: { ctrlKey?: boolean; metaKey?: boolean }): boolean {
  return Boolean(event.metaKey || event.ctrlKey) || (!supportsBrowserDraftUrl() && newChatOpensNewTab(event))
}

export function startSimplifiedAgentSession(
  agent: Pick<SimplifiedAgent, 'connectionId' | 'profile' | 'targetProfile'>,
  options?: { preservePendingProject?: boolean }
): void {
  if (!options?.preservePendingProject) {
    clearPendingPortalProjectNewChat()
  }

  setWorkspaceScope('sessions')
  noteUserSessionOpen()

  if (agent.connectionId) {
    newSessionInAgent({
      connectionId: agent.connectionId,
      profile: agent.profile,
      ...(agent.targetProfile ? { targetProfile: agent.targetProfile } : {})
    })
  } else {
    newSessionInProfile(agent.profile)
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

/** File under the served profile, but open through the roster alias the user picked. */
export function startProjectSession(
  agent: SimplifiedAgent,
  project: PortalProject,
  allAgentSessionIds: readonly string[],
  onSplit?: NewSessionSplitHandler,
  stack = false
): void {
  const owner = agentOwner(agent)
  armPortalProjectNewChat(owner, project.id, allAgentSessionIds, $selectedStoredSessionId.get(), {
    backend: Boolean(project.backend)
  })

  if (stack && onSplit) {
    onSplit('center', {
      ...(project.path ? { cwd: project.path } : {}),
      ...newSessionSplitTarget(agent),
      claimPendingProject: true
    })
  } else if (project.path) {
    noteUserSessionOpen()
    requestStartWorkSession(project.path, undefined, {
      owner: {
        connectionId: owner.connectionId ?? activeGatewayConnectionId() ?? 'local',
        profile: agent.profile,
        ...(agent.targetProfile ? { targetProfile: agent.targetProfile } : {})
      }
    })
  } else {
    startSimplifiedAgentSession(agent, { preservePendingProject: true })
  }

  requestComposerFocus()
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
