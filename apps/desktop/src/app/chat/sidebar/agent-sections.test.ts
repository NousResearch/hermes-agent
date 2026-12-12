import { describe, expect, it } from 'vitest'

import { botMetaKey } from '@/plugins/hermes-bots/data'
import { resolveBotConnectionRoute } from '@/plugins/hermes-bots/routing'
import type { RosterRow } from '@/plugins/hermes-bots/types'

import { agentRosterRow, agentSectionRoster } from './agent-sections'
import type { SimplifiedAgent } from './use-simplified-agents'

/** Lab box lists `research`, which its `default` profile serves. */
const research: SimplifiedAgent = {
  connectionId: 'lab',
  gateway: 'Lab box',
  id: 'lab/research',
  label: 'research',
  profile: 'research',
  targetProfile: 'default'
}

const labDefault: RosterRow = { name: 'default', connectionId: 'lab', sourceScoped: true }

describe('agentRosterRow', () => {
  it('keeps an agent another profile serves on its own row, routed to the profile serving it', () => {
    const own: RosterRow = { name: 'research', connectionId: 'lab', sourceScoped: true, targetProfile: 'default' }

    expect(agentRosterRow(research, [labDefault, own], 'studio')).toBe(own)

    // Not in the roster yet: the row made up for it keeps its own key and still reaches its backend.
    const unlisted = agentRosterRow(research, [labDefault], 'studio')

    expect(botMetaKey(unlisted)).toBe('lab::research')
    expect(resolveBotConnectionRoute(unlisted).route).toMatchObject({
      connectionId: 'lab',
      profile: 'research',
      targetProfile: 'default'
    })
  })

  it('never files a profile under the row of an agent it serves', () => {
    const alias: RosterRow = { name: 'research', connectionId: 'lab', sourceScoped: true, targetProfile: 'default' }
    const labDefaultAgent: SimplifiedAgent = {
      connectionId: 'lab',
      gateway: 'Lab box',
      id: 'lab/default',
      label: 'default',
      profile: 'default'
    }

    // Only the alias is in the roster so far: `default` gets a row of its own, not `research`'s.
    expect(botMetaKey(agentRosterRow(labDefaultAgent, [alias], 'studio'))).toBe('lab::default')
  })
})

describe('agentSectionRoster', () => {
  it('walks every roster row plus each listed agent’s made-up row, once per membership key', () => {
    const listed: RosterRow = { name: 'research', connectionId: 'lab', sourceScoped: true, targetProfile: 'default' }
    const studio: SimplifiedAgent = {
      connectionId: 'studio',
      gateway: 'Studio',
      id: 'studio/ops',
      label: 'ops',
      profile: 'ops'
    }

    const rows = agentSectionRoster([research, studio], [labDefault, listed], 'studio')

    // `research` is in the roster already: its own row, not a second made-up one.
    expect(rows.map(row => botMetaKey(row))).toEqual(['lab::default', 'lab::research', 'studio::ops'])
    expect(rows[1]).toBe(listed)
  })
})
