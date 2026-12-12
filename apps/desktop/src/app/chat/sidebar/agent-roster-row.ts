import { screenBotForRoute } from '@/plugins/hermes-bots/screen-portal'
import type { RosterRow } from '@/plugins/hermes-bots/types'

/** The fields `agentRosterRow` needs. Structural so the sidebar sort can resolve a row without
 *  importing the agent-list hook (that hook is the caller). */
export interface AgentRosterIdentity {
  connectionId: string | null
  profile: string
  targetProfile?: string
}

/** The roster row an agent's Bot Mode membership lives on: the one the lists group by and the agent
 *  menu files under. `owner` is the machine that supplies the profile list. The row is the one named
 *  exactly as the agent is listed: the classic pane files an agent another profile serves
 *  (`targetProfile`) apart from that profile, in both directions. */
export function agentRosterRow(agent: AgentRosterIdentity, roster: RosterRow[], owner: null | string): RosterRow {
  const route = { connectionId: agent.connectionId, profile: agent.profile }
  const row = screenBotForRoute(route, roster, (candidate, profile) => candidate.profile === profile)

  if (roster.includes(row)) {
    return row
  }

  // Without the fleet union the machine that supplies the profile list answers with unscoped rows
  // (no connection on them): those are its agents, and only its. Another machine never borrows a
  // row by name.
  const unscoped =
    route.connectionId === owner
      ? roster.find(bot => !bot.connectionId && !bot.sourceScoped && !bot.remoteSource && bot.name === route.profile)
      : undefined

  // A row made up for an agent the roster does not list yet still routes to the profile serving it.
  return unscoped ?? { ...row, targetProfile: agent.targetProfile || agent.profile }
}
