import { describe, expect, it } from 'vitest'

import type { DesktopAgentRoster } from '@/global'

import { agentNameWithMachine, resolveChatAgent, resolveChatTabAgent } from './chat-agent-identity'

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
      activeConnectionId: 'alpha',
      profiles: [LOCAL_DEFAULT],
      roster: ROSTER,
      sessionId: 'remote-chat',
      sessions: [CHAT]
    })

    expect(agent).toEqual({ connectionId: 'beta', profile: 'default', title: 'Beta Hermes' })
  })

  it('keeps the active gateway’s profile label for a local chat', () => {
    const agent = resolveChatAgent({
      activeConnectionId: 'alpha',
      profiles: [LOCAL_DEFAULT],
      roster: ROSTER,
      sessionId: 'local-chat',
      sessions: [{ id: 'local-chat', message_count: 1, profile: 'default', title: 'Local notes' } as never]
    })

    expect(agent).toEqual({ connectionId: null, profile: 'default', title: 'Hermes' })
  })
})

describe('resolveChatTabAgent', () => {
  it('resolves a listed session row just like resolveChatAgent', () => {
    const agent = resolveChatTabAgent({
      activeConnectionId: 'alpha',
      fallbackOwner: { connectionId: 'alpha', profile: 'default' },
      profiles: [LOCAL_DEFAULT],
      roster: ROSTER,
      sessionId: 'remote-chat',
      sessions: [CHAT]
    })

    expect(agent).toEqual({ connectionId: 'beta', profile: 'default', title: 'Beta Hermes' })
  })

  it('falls back to the provided owner route and targetProfile when no row is listed', () => {
    const agent = resolveChatTabAgent({
      activeConnectionId: 'alpha',
      fallbackOwner: { connectionId: 'beta', profile: 'router', targetProfile: 'agent-b' },
      profiles: [LOCAL_DEFAULT],
      roster: {
        ...ROSTER,
        agents: [
          ...ROSTER.agents,
          {
            connectionId: 'beta',
            connectionKind: 'ssh',
            connectionLabel: 'Beta',
            handle: 'agent-b-beta',
            profile: 'agent-b',
            profileMetadata: { title: 'Agent B' }
          }
        ]
      },
      sessionId: 'draft-tile',
      sessions: []
    })

    expect(agent).toEqual({ connectionId: 'beta', profile: 'agent-b', title: 'Agent B' })
  })

  it('distinguishes same-named default profiles across connections on fallback', () => {
    const agent = resolveChatTabAgent({
      activeConnectionId: 'alpha',
      fallbackOwner: { connectionId: 'beta', profile: 'default' },
      profiles: [LOCAL_DEFAULT],
      roster: ROSTER,
      sessionId: null,
      sessions: []
    })

    expect(agent).toEqual({ connectionId: 'beta', profile: 'default', title: 'Beta Hermes' })
  })

  it('returns null when neither a listed row nor a fallback owner exists', () => {
    expect(
      resolveChatTabAgent({
        activeConnectionId: 'alpha',
        fallbackOwner: null,
        profiles: [LOCAL_DEFAULT],
        roster: ROSTER,
        sessionId: 'missing-chat',
        sessions: []
      })
    ).toBeNull()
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
