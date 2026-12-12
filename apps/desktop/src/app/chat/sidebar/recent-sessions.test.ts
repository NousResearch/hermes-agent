import { describe, expect, it } from 'vitest'

import type { SessionInfo } from '@/hermes'

import { portalRecentRows, selectedAgentRecents } from './recent-sessions'
import { sessionRowKey } from './simplified-session-identity'
import { agentKey, type SimplifiedAgent } from './use-simplified-agents'

const agent = (connectionId: string, profile: string): SimplifiedAgent =>
  ({
    connectionId,
    profile,
    id: JSON.stringify([connectionId, profile]),
    label: profile,
    gateway: connectionId
  }) as SimplifiedAgent

const row = (id: string): SessionInfo => ({ id, started_at: 1, last_active: 1 }) as SessionInfo

describe('selectedAgentRecents', () => {
  const lana = agent('lan', 'default')
  const mila = agent('lan', 'mila')
  const a = row('a')
  const b = row('b')
  const c = row('c')
  const byAgent = new Map([
    [agentKey(lana), [a, b]],
    [agentKey(mila), [c]]
  ])

  it("lists only the selected agent's chats", () => {
    expect(selectedAgentRecents([lana, mila], byAgent, 'lan', 'default', new Set())).toEqual([a, b])
    expect(selectedAgentRecents([lana, mila], byAgent, 'lan', 'mila', new Set())).toEqual([c])
  })

  it('leaves out pinned chats', () => {
    expect(selectedAgentRecents([lana], byAgent, 'lan', 'default', new Set([sessionRowKey(a)]))).toEqual([b])
  })

  it('is empty when no agent is selected', () => {
    expect(selectedAgentRecents([lana], byAgent, 'lan', 'nobody', new Set())).toEqual([])
  })
})

describe('portalRecentRows', () => {
  const lana = agent('lan', 'default')
  const local = { ...agent('', 'default'), connectionId: null } as unknown as SimplifiedAgent
  const a = row('a')
  const b = row('b')
  const byAgent = new Map([
    [agentKey(lana), [a, b]],
    [agentKey(local), [b]]
  ])
  const base = {
    activeConnection: 'lan',
    activeProfile: 'default',
    agents: [lana, local],
    enabled: true,
    filtering: false,
    searching: false,
    owner: null,
    pinnedIds: new Set<string>(),
    sessionsByAgent: byAgent,
    sort: (rows: SessionInfo[]) => rows
  }

  it("lists the selected agent's chats when enabled", () => {
    expect(portalRecentRows(base)).toEqual([a, b])
  })

  it('is empty when Settings has it off', () => {
    expect(portalRecentRows({ ...base, enabled: false })).toEqual([])
  })

  it('is empty while a search or filter is showing', () => {
    expect(portalRecentRows({ ...base, searching: true })).toEqual([])
    expect(portalRecentRows({ ...base, filtering: true })).toEqual([])
  })

  it('falls back to the sidebar owner when no connection is active, so a local agent still lists', () => {
    expect(portalRecentRows({ ...base, activeConnection: null, agents: [lana], owner: 'lan' })).toEqual([a, b])
    expect(portalRecentRows({ ...base, activeConnection: null, agents: [local], owner: null })).toEqual([b])
  })

  it('hands the rows to the sidebar sort', () => {
    expect(portalRecentRows({ ...base, sort: rows => [...rows].reverse() })).toEqual([b, a])
  })
})
