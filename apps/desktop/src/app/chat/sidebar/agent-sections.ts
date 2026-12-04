import { useStore } from '@nanostores/react'
import { useMemo } from 'react'

import { $botMeta, $lastRoster } from '@/plugins/hermes-bots/data'
import { screenBotOwnFirst } from '@/plugins/hermes-bots/screen-portal'
import type { RosterRow } from '@/plugins/hermes-bots/types'
import { $botSections, groupRowsBySection, type SectionBlock } from '@/plugins/hermes-bots/user-sections'

import { useBotModeLoaded } from './simplified-bot-chat-row'
import { agentOwner, type SimplifiedAgent, useSimplifiedOwner } from './use-simplified-agents'

export type AgentSectionBlock = SectionBlock<SimplifiedAgent>

/** The roster row an agent's Bot Mode membership lives on: the one the lists group by and the agent
 *  menu files under. `owner` is the machine that supplies the profile list. */
export function agentRosterRow(agent: SimplifiedAgent, roster: RosterRow[], owner: null | string): RosterRow {
  const route = agentOwner(agent)
  const row = screenBotOwnFirst(route, roster)

  if (roster.includes(row) || route.connectionId !== owner) {
    return row
  }

  // Without the fleet union the machine that supplies the profile list answers with unscoped rows
  // (no connection on them): those are its agents, and only its. Another machine never borrows a
  // row by name.
  return (
    roster.find(bot => !bot.connectionId && !bot.sourceScoped && !bot.remoteSource && bot.name === route.profile) ?? row
  )
}

/** `agentRosterRow` for one agent, live. */
export function useAgentRosterRow(agent: SimplifiedAgent): RosterRow {
  const roster = useStore($lastRoster)
  const owner = useSimplifiedOwner()

  return useMemo(() => agentRosterRow(agent, roster, owner), [agent, owner, roster])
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
