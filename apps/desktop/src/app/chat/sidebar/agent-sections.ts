import { useStore } from '@nanostores/react'
import { useMemo } from 'react'

import { $botMeta, $lastRoster, botMetaKey } from '@/plugins/hermes-bots/data'
import { screenBotForRoute } from '@/plugins/hermes-bots/screen-portal'
import type { RosterRow } from '@/plugins/hermes-bots/types'
import { $botSections, groupRowsBySection, type SectionBlock } from '@/plugins/hermes-bots/user-sections'

import { useBotModeLoaded } from './simplified-bot-chat-row'
import { type SimplifiedAgent, useSimplifiedOwner } from './use-simplified-agents'

export type AgentSectionBlock = SectionBlock<SimplifiedAgent>

/** The roster row an agent's Bot Mode membership lives on: the one the lists group by and the agent
 *  menu files under. `owner` is the machine that supplies the profile list. The row is the one named
 *  exactly as the agent is listed: the classic pane files an agent another profile serves
 *  (`targetProfile`) apart from that profile, in both directions. */
export function agentRosterRow(agent: SimplifiedAgent, roster: RosterRow[], owner: null | string): RosterRow {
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

/** `agentRosterRow` for one agent, live. */
export function useAgentRosterRow(agent: SimplifiedAgent): RosterRow {
  const roster = useStore($lastRoster)
  const owner = useSimplifiedOwner()

  return useMemo(() => agentRosterRow(agent, roster, owner), [agent, owner, roster])
}

/** The rows a section rename or delete walks for members: the roster plus the row each listed agent
 *  files under, once per membership key. A redesign list files agents the roster does not hold yet
 *  under made-up rows (`agentRosterRow`); walking the roster alone would leave those members filed
 *  in a deleted section. */
export function agentSectionRoster(
  agents: readonly SimplifiedAgent[],
  roster: RosterRow[],
  owner: null | string
): RosterRow[] {
  const rows = new Map<string, RosterRow>()

  for (const row of [...roster, ...agents.map(agent => agentRosterRow(agent, roster, owner))]) {
    const key = botMetaKey(row)

    if (!rows.has(key)) {
      rows.set(key, row)
    }
  }

  return [...rows.values()]
}

/** Bot Mode's roster sections (the folders the classic Bots pane files bots into) for a redesign
 *  agent list: the same section list and the same per-bot membership, split the same way (sections
 *  in their stored order, then everything unfiled). Null while Bot Mode is off or no section exists,
 *  so the list renders flat exactly as before sections. */
export function useAgentSections(): ((agents: readonly SimplifiedAgent[]) => AgentSectionBlock[]) | null {
  const botMode = useBotModeLoaded()
  const sections = useStore($botSections)
  const meta = useStore($botMeta)
  const roster = useStore($lastRoster)
  const owner = useSimplifiedOwner()

  return useMemo(() => {
    if (!botMode || !sections.length) {
      return null
    }

    return agents =>
      groupRowsBySection(
        agents.map(agent => ({ agent, bot: agentRosterRow(agent, roster, owner) })),
        sections,
        meta
      ).map(block => ({ ...block, rows: block.rows.map(row => row.agent) }))
  }, [botMode, meta, owner, roster, sections])
}
