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

  $fleetRoster.set({
    agents: [],
    sources: [source('night-owl', 'connect-on-demand'), source('studio'), source('manual', 'connect-on-demand')]
  })
  expect(cloudMachineAsleep('night-owl')).toBe(true)
  expect(cloudMachineAsleep('studio')).toBe(false)
  expect(cloudMachineAsleep('manual')).toBe(false)
  expect(cloudMachineAsleep('vps')).toBe(false)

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

it('never lets a background dial reach a Cloud machine the roster has not confirmed awake (boot, failed enumeration)', () => {
  $connectionsRegistry.set({
    connections: [row('night-owl', 'cloud', 'm-sleep'), row('studio', 'cloud', 'm-run')],
    primary: 'local',
    secureTokenStorage: true,
    version: 2
  })

  // Boot: no roster yet. Unknown is asleep for background, a user's open still dials.
  expect(cloudMachineAsleep('night-owl')).toBe(true)
  expect(() => assertCloudMachineAwake('night-owl', false)).toThrow(/asleep/)
  expect(() => assertCloudMachineAwake('night-owl', true)).not.toThrow()

  // A roster that reported only some sources, or whose enumeration of this one failed.
  $fleetRoster.set({ agents: [], sources: [source('night-owl', 'roster enumeration timed out')] })
  expect(cloudMachineAsleep('night-owl')).toBe(true)
  expect(cloudMachineAsleep('studio')).toBe(true)

  $fleetRoster.set({ agents: [], sources: [source('studio')] })
  expect(cloudMachineAsleep('studio')).toBe(false)
})

it('leaves a sleeping agent that Light added from the Portal alone until the user opens it', () => {
  $connectionsRegistry.set({
    connections: [{ ...row('atlas', 'cloud'), portalAgentId: 'agt_1' }],
    primary: 'local',
    secureTokenStorage: true,
    version: 2
  })
  $fleetRoster.set({ agents: [], sources: [source('atlas', 'connect-on-demand')] })

  expect(cloudMachineAsleep('atlas')).toBe(true)
  expect(() => assertCloudMachineAwake('atlas', false)).toThrow(/asleep/)
  expect(() => assertCloudMachineAwake('atlas', true)).not.toThrow()

  $fleetRoster.set({ agents: [], sources: [source('atlas')] })
  expect(cloudMachineAsleep('atlas')).toBe(false)
})
