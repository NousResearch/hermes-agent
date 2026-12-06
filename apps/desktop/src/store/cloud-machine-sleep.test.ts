import { afterEach, expect, it } from 'vitest'

import type { DesktopAgentRoster, DesktopConnectionsRegistry } from '@/global'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { $fleetRoster } from '@/store/fleet-roster'

import { assertCloudMachineAwake, cloudMachineAsleep } from './cloud-machine-sleep'

const row = (id: string, kind: 'cloud' | 'remote', machineId?: string) => ({
  id,
  kind,
  label: id,
  tokenPreview: null,
  tokenSet: false,
  ...(machineId ? { cloudAccountId: 'acct', cloudMachineId: machineId } : {})
})

const source = (connectionId: string, error?: string): DesktopAgentRoster['sources'][number] => ({
  connectionId,
  label: connectionId,
  kind: 'cloud',
  reachable: true,
  ...(error ? { error } : {})
})

afterEach(() => {
  $connectionsRegistry.set(null)
  $fleetRoster.set(null)
})

it('reads a synced Cloud row the roster defers as asleep, refuses only its background dials, and never a manual row', () => {
  const registry: DesktopConnectionsRegistry = {
    connections: [
      row('night-owl', 'cloud', 'm-sleep'),
      row('studio', 'cloud', 'm-run'),
      row('manual', 'cloud'),
      row('vps', 'remote')
    ],
    primary: 'local',
    secureTokenStorage: true,
    version: 2
  }

  $connectionsRegistry.set(registry)
  // Not reported yet: asleep only for a caller that waits for the listing.
  expect(cloudMachineAsleep('night-owl')).toBe(false)
  expect(cloudMachineAsleep('night-owl', { untilListed: true })).toBe(true)

  $fleetRoster.set({
    agents: [],
    sources: [source('night-owl', 'connect-on-demand'), source('studio'), source('manual', 'connect-on-demand')]
  })
  expect(cloudMachineAsleep('night-owl')).toBe(true)
  expect(cloudMachineAsleep('studio', { untilListed: true })).toBe(false)
  expect(cloudMachineAsleep('manual', { untilListed: true })).toBe(false)
  expect(cloudMachineAsleep('vps', { untilListed: true })).toBe(false)

  expect(() => assertCloudMachineAwake('night-owl', false)).toThrow(/asleep/)
  expect(() => assertCloudMachineAwake('night-owl', true)).not.toThrow()
  expect(() => assertCloudMachineAwake('studio', false)).not.toThrow()
})

it('treats a hand-saved remote row the sync adopted (machine link, kind kept) as the Cloud machine it is', () => {
  $connectionsRegistry.set({
    connections: [row('mine', 'remote', 'm-sleep')],
    primary: 'local',
    secureTokenStorage: true,
    version: 2
  })
  $fleetRoster.set({ agents: [], sources: [source('mine', 'connect-on-demand')] })

  expect(cloudMachineAsleep('mine')).toBe(true)
  expect(() => assertCloudMachineAwake('mine', false)).toThrow(/asleep/)
})
