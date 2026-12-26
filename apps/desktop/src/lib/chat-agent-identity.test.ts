import { describe, expect, it } from 'vitest'

import type { DesktopAgentRoster } from '@/global'

import { agentNameWithMachine, chatHostLabel, resolveChatAgent } from './chat-agent-identity'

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

describe('chatHostLabel', () => {
  it('shows the local label for the local connection (null or "local")', () => {
    expect(chatHostLabel(null, ROSTER, 'This device')).toBe('This device')
    expect(chatHostLabel('local', ROSTER, 'This device')).toBe('This device')
    expect(chatHostLabel(undefined, ROSTER, 'This device')).toBe('This device')
  })

  it('shows the roster connection label for a remote machine', () => {
    expect(chatHostLabel('beta', ROSTER, 'This device')).toBe('Beta')
    expect(chatHostLabel('alpha', ROSTER, 'This device')).toBe('Alpha')
  })

  it('falls back to the raw connection id when the roster has not listed it yet', () => {
    expect(chatHostLabel('gamma', ROSTER, 'This device')).toBe('gamma')
    expect(chatHostLabel('gamma', null, 'This device')).toBe('gamma')
  })
})
