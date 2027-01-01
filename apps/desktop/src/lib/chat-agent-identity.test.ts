import { describe, expect, it } from 'vitest'

import type { DesktopAgentRoster } from '@/global'

import { agentNameWithMachine, resolveChatAgent } from './chat-agent-identity'

const LOCAL_DEFAULT = {
  display_name: 'Hermes',
  has_env: false,
  is_default: true,
  model: null,
  name: 'default',
  path: '/profiles/default',
  provider: null,
  skill_count: 0
}

const ROSTER: DesktopAgentRoster = {
  agents: [
    {
      connectionId: 'alpha',
      connectionKind: 'local',
      connectionLabel: 'Alpha',
      handle: 'default-alpha',
      profile: 'default',
      profileMetadata: { title: 'Alpha Hermes' }
    },
    {
      connectionId: 'beta',
      connectionKind: 'ssh',
      connectionLabel: 'Beta',
      handle: 'default-beta',
      profile: 'default',
      profileMetadata: { title: 'Beta Hermes' }
    }
  ],
  primaryConnectionId: 'alpha',
  sources: [
    { connectionId: 'alpha', kind: 'local', label: 'Alpha', reachable: true },
    { connectionId: 'beta', kind: 'ssh', label: 'Beta', reachable: true }
  ]
}

const CHAT = {
  connection_id: 'beta',
  id: 'remote-chat',
  message_count: 3,
  profile: 'default',
  title: 'Remote notes'
} as never

describe('resolveChatAgent', () => {
  it('names the machine that owns the chat when two gateways share the “default” profile', () => {
    const agent = resolveChatAgent({
      profiles: [LOCAL_DEFAULT],
      profilesConnectionId: 'alpha',
      roster: ROSTER,
      sessionId: 'remote-chat',
      sessions: [CHAT]
    })

    expect(agent).toEqual({ connectionId: 'beta', profile: 'default', title: 'Beta Hermes' })
  })

  it('shows the general name, not the other machine’s, while a local agent is still unknown', () => {
    const agent = resolveChatAgent({
      profiles: [],
      profilesConnectionId: 'alpha',
      roster: { ...ROSTER, agents: ROSTER.agents.slice(1), sources: [] },
      sessionId: 'local-chat',
      sessions: [{ id: 'local-chat', message_count: 1, profile: 'default', title: 'Local notes' } as never]
    })

    expect(agent?.title).toBe('Hermes')
  })

  it('does not bring back a title this window saw cleared from the roster’s older copy', () => {
    const named = (meta?: Record<string, { localClearedTitle?: string; title?: string }>) =>
      resolveChatAgent({
        meta,
        profiles: [LOCAL_DEFAULT],
        profilesConnectionId: 'alpha',
        roster: {
          ...ROSTER,
          agents: [
            ROSTER.agents[0],
            { ...ROSTER.agents[1], profileMetadata: { display_name: 'Operator', title: 'Beta Hermes' } }
          ]
        },
        sessionId: 'remote-chat',
        sessions: [CHAT]
      })?.title

    // No record here: the roster's copy is all this window knows.
    expect(named()).toBe('Beta Hermes')
    expect(named({ 'beta::default': {} })).toBe('Beta Hermes')
    expect(named({ 'beta::default': { localClearedTitle: 'Beta Hermes' } })).toBe('Operator')
    expect(named({ 'beta::default': { localClearedTitle: 'Older' } })).toBe('Beta Hermes')
    expect(named({ 'beta::default': { title: 'Renamed' } })).toBe('Renamed')
  })

  it('keeps the active gateway’s profile label for a local chat', () => {
    const agent = resolveChatAgent({
      profiles: [LOCAL_DEFAULT],
      profilesConnectionId: 'alpha',
      roster: ROSTER,
      sessionId: 'local-chat',
      sessions: [{ id: 'local-chat', message_count: 1, profile: 'default', title: 'Local notes' } as never]
    })

    expect(agent).toEqual({ connectionId: null, profile: 'default', title: 'Hermes' })
  })
})

describe('agentNameWithMachine', () => {
  const nameOf = (profile: object, label: string, connectionId = 'alpha', ownerLabel?: string) =>
    agentNameWithMachine({
      activeConnectionId: 'alpha',
      browserHost: 'planner',
      connectionId,
      ownerLabel,
      profile: 'default',
      profiles: [{ ...LOCAL_DEFAULT, ...profile }],
      registry: null,
      roster: { ...ROSTER, sources: [{ connectionId, kind: 'local', label, reachable: true }] }
    })

  it('puts the machine after the agent, once', () => {
    // An untitled default agent's display name IS the machine's.
    expect(nameOf({ display_name: 'Spark', display_name_from_machine: true }, 'Spark')).toBe('Hermes (Spark)')
    expect(nameOf({ display_name: 'Marco' }, 'Spark')).toBe('Marco (Spark)')
    expect(nameOf({}, 'Spark', 'beta')).toBe('Beta Hermes (Spark)')
  })

  it('prefers the name Bot Mode published, unless that is only the machine', () => {
    expect(nameOf({}, 'Spark', 'beta', 'Research Assistant')).toBe('Research Assistant (Spark)')
    expect(nameOf({ display_name_from_machine: true }, 'Spark', 'alpha', 'Spark')).toBe('Hermes (Spark)')
  })

  it.each(['This device', '127.0.0.1:9119', 'planner'])('leaves out %s, which is no name', label => {
    expect(nameOf({ display_name: 'Marco' }, label)).toBe('Marco')
  })
})
