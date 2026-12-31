import { atom, computed } from 'nanostores'

import { mainChatOccupied } from '@/app/open-session'
import { $routeOverlayOpen } from '@/app/routes'
import { setWorkspaceScope } from '@/components/pane-shell/workspace-scope'
import type { SessionInfo } from '@/hermes'
import { supportsBrowserDraftUrl } from '@/lib/browser-session-url'
import { $pendingBotOpen } from '@/plugins/hermes-bots/shared'
import { $hermesStarting } from '@/store/boot'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { $fleetRoster, agentBackendProfile } from '@/store/fleet-roster'
import { $showsAdvancedChrome } from '@/store/interface-mode'
import { clearPendingPortalProjectNewChat } from '@/store/portal-projects'
import { type AgentProfileRoute, newSessionInAgent, newSessionInProfile } from '@/store/profile'
import { $activeSessionId, $selectedStoredSessionId } from '@/store/session'
import { $focusedStoredSessionId, $frontContentPane } from '@/store/session-focus'
import { noteUserSessionOpen } from '@/store/session-open-intent'
import { $workspaceAgents } from '@/store/workspace-agent'

import { agentKey, sessionAgentKey, type SimplifiedAgent } from './use-simplified-agents'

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

/** The agent New chat starts because a group chat (any plugin workspace that published one) is in front,
 *  as the exact route to open. Null otherwise, and under a page covering the chats: New chat then
 *  follows the chat viewed last. */
export const $frontWorkspaceAgent = computed(
  [$frontContentPane, $workspaceAgents, $routeOverlayOpen, $fleetRoster, $connectionsRegistry],
  (pane, agents, covered, roster, registry): AgentProfileRoute | null => {
    const agent = pane && !covered ? agents[pane] : undefined

    if (!agent) {
      return null
    }

    const targetProfile = agentBackendProfile(agent, roster, registry)

    return targetProfile && targetProfile !== agent.profile ? { ...agent, targetProfile } : agent
  }
)

/** The agent whose card was just clicked, while its chat is on the way: it counts as viewed at once, because
 *  that chat takes seconds to arrive over a slow link (#179294). A chat fronted since is the later choice. */
export const $openingAgentKey = atom<string | undefined>(undefined)

// A group chat's pane, else the chat being worked in.
const $frontChat = computed([$frontContentPane, $focusedStoredSessionId], (pane, session) =>
  pane?.startsWith('plugin-workspace:') ? pane : session
)

let openedOver: null | string = null

$pendingBotOpen.listen(pending => {
  openedOver = $frontChat.get()
  $openingAgentKey.set(pending?.key)
})
$frontChat.listen(front => {
  if (front && front !== openedOver) {
    $openingAgentKey.set(undefined)
  }
})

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
