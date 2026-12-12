import { useStore } from '@nanostores/react'
import { useMemo } from 'react'

import { $botMeta, $lastRoster } from '@/plugins/hermes-bots/data'
import type { RosterRow } from '@/plugins/hermes-bots/types'
import { $botSections, groupRowsBySection, type SectionBlock } from '@/plugins/hermes-bots/user-sections'

import { agentRosterRow } from './agent-roster-row'
import { useBotModeLoaded } from './simplified-bot-chat-row'
import { type SimplifiedAgent, useSimplifiedOwner } from './use-simplified-agents'

export type AgentSectionBlock = SectionBlock<SimplifiedAgent>
export { agentRosterRow }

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
