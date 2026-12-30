import { atom } from 'nanostores'

import { agentSidebarKey, type AgentSidebarOwner, savedAgentDepths } from './agent-sidebar-preferences'

/** What the last list says about one agent's chats. A flag is absent while nothing the backend sent
 *  tells: the sidebar then goes by whether the shared page came back full. */
export interface AgentChatPage {
  /** Every chat the agent has, listed or not. Absent on a backend that does not count. */
  total?: number
  /** The agent's chats in the list. */
  loaded: number
  /** Older local chats exist. */
  recents?: boolean
  /** Older messaging chats exist. */
  messaging?: boolean
  /** Why the agent's own list could not be read. */
  error?: string
}

/** By `agentChatPageKey`: two machines can each have an agent of the same name. */
export const $agentChatPages = atom<Readonly<Record<string, AgentChatPage>>>({})

/** How many of its own chats an agent's Load more has opened, by `agentSidebarKey`. `$sessionsLimit`
 *  is one page shared by every agent, so it cannot say this. */
export const $agentChatDepths = atom<Readonly<Record<string, number>>>(savedAgentDepths())

/** A row without a machine is from the window's own, whichever that is. */
export const agentChatPageKey = (connectionId: null | string | undefined, profile: null | string | undefined): string =>
  connectionId?.trim()
    ? agentSidebarKey({ connectionId, profile: profile || 'default' })
    : JSON.stringify(['', profile?.trim() || 'default'])

/** Whether the window's own machine (`owner`) is the one the agent lives on. */
export const isOwnAgent = (agent: AgentSidebarOwner, owner: null | string): boolean =>
  agentSidebarKey(agent) === agentSidebarKey({ connectionId: owner, profile: agent.profile })

/** The page of an agent the sidebar lists. */
export function agentChatPage(
  pages: Readonly<Record<string, AgentChatPage>>,
  agent: AgentSidebarOwner,
  owner: null | string
): AgentChatPage | undefined {
  return (
    (isOwnAgent(agent, owner) ? pages[agentChatPageKey(null, agent.profile)] : undefined) ??
    pages[agentSidebarKey(agent)]
  )
}

/** Unchanged pages keep the object: a refresh that changed nothing must not redraw the sidebar. */
export function setAgentChatPages(pages: Record<string, AgentChatPage>): void {
  if (JSON.stringify(pages) !== JSON.stringify($agentChatPages.get())) {
    $agentChatPages.set(pages)
  }
}

export function resetAgentChatPages(): void {
  $agentChatPages.set({})
  $agentChatDepths.set(savedAgentDepths())
}
