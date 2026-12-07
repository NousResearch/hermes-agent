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

// One status for every surface (`machineState`): a Hermes Cloud machine asleep, or the window's own
// parked on a refused Nous login, reads CONNECTED on the Machines page as in the sidebar and popover.
describe('a Hermes Cloud machine asleep or waiting on sign-in', () => {
  it('reads CONNECTED, never no-status or a pending socket', () => {
    const asleep = roster([
      { connectionId: 'night-owl', label: 'Night owl', kind: 'cloud', reachable: true, error: 'connect-on-demand' }
    ])

    expect(
      connectionStatus('night-owl', { activeConnectionId: 'local', cloud: true, gatewayState: 'open', roster: asleep })
    ).toBe('online')
    expect(
      connectionStatus('night-owl', {
        activeConnectionId: 'night-owl',
        cloud: true,
        gatewayState: 'idle',
        roster: null
      })
    ).toBe('online')
    expect(
      connectionStatus('night-owl', {
        activeConnectionId: 'night-owl',
        cloud: true,
        gatewayState: 'connecting',
        roster: null
      })
    ).toBe('pending')
  })
})
