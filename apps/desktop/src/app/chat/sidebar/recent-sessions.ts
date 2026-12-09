import type { SessionInfo } from '@/hermes'

import { sessionRowKey } from './simplified-session-identity'
import { agentKey, type SimplifiedAgent } from './use-simplified-agents'

/** The selected agent's unpinned chats, unsorted: the agent whose gateway and profile are active,
 *  minus whatever Pinned already shows. Empty when no agent matches. */
export function selectedAgentRecents(
  agents: readonly SimplifiedAgent[],
  sessionsByAgent: ReadonlyMap<string, SessionInfo[]>,
  activeConnection: null | string | undefined,
  activeProfile: null | string | undefined,
  pinnedIds: ReadonlySet<string>
): SessionInfo[] {
  const selected = agents.find(agent => agent.connectionId === activeConnection && agent.profile === activeProfile)

  if (!selected) {
    return []
  }

  return (sessionsByAgent.get(agentKey(selected)) ?? []).filter(row => !pinnedIds.has(sessionRowKey(row)))
}

interface PortalRecentInput {
  activeConnection: null | string | undefined
  activeProfile: null | string | undefined
  agents: readonly SimplifiedAgent[]
  /** Off in Settings. */
  enabled: boolean
  /** A search or a status filter is showing: nothing to list. */
  filtering: boolean
  searching: boolean
  owner: null | string
  pinnedIds: ReadonlySet<string>
  sessionsByAgent: ReadonlyMap<string, SessionInfo[]>
  sort: (rows: SessionInfo[]) => SessionInfo[]
}

/** What the sidebar's Recent section lists. The active connection falls back to the sidebar's owner,
 *  as the agent cards do, so a local agent (no active connection id) still matches. */
export function portalRecentRows(input: PortalRecentInput): SessionInfo[] {
  if (!input.enabled || input.searching || input.filtering) {
    return []
  }

  const { activeConnection, activeProfile, agents, owner, pinnedIds, sessionsByAgent } = input

  return input.sort(selectedAgentRecents(agents, sessionsByAgent, activeConnection ?? owner, activeProfile, pinnedIds))
}
