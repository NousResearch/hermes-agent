import { describe, expect, it } from 'vitest'

import type { DesktopAgentRoster } from '@/global'

import { connectionStatus } from './connection-status'

const roster = (sources: DesktopAgentRoster['sources']): DesktopAgentRoster => ({ agents: [], sources })

describe('connectionStatus', () => {
  it('gives a deferred (connect-on-demand) source no status, even with last-known agents, and reads probed ones', () => {
    const facts = {
      activeConnectionId: 'local',
      gatewayState: 'open' as const,
      roster: roster([
        { connectionId: 'night-owl', label: 'Night owl', kind: 'cloud', reachable: true, error: 'connect-on-demand' },
        { connectionId: 'studio', label: 'Studio', kind: 'cloud', reachable: false, error: '404' },
        { connectionId: 'vps', label: 'VPS', kind: 'remote', reachable: true }
      ])
    }

    expect(connectionStatus('night-owl', facts)).toBeNull()
    expect(connectionStatus('studio', facts)).toBe('offline')
    expect(connectionStatus('vps', facts)).toBe('online')
  })
})
