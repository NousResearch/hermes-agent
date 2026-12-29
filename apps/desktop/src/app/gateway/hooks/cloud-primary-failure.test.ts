// @vitest-environment jsdom
import { afterEach, expect, it } from 'vitest'

import {
  notePrimaryDialOutcome,
  parkCloudPrimaryBoot,
  retryUnlessWaitingOnUser
} from '@/app/gateway/hooks/cloud-primary'
import { $cloudDialFailures } from '@/store/cloud-dial-failure'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { $primaryGatewayRoute } from '@/store/gateway-primary-route'
import { machineState } from '@/store/machine-status'
import { $connection } from '@/store/session'

// "Always Connected" covers a Cloud machine that is asleep or waiting on a sign-in, never a real
// failure. The app start parks a Cloud primary only for its cold start (a timeout, the ticket mint's
// unreachable host); a stopped machine, lost access, an update it needs or a local gateway that will
// not start keep the start's failure, and a user's dial that met one reads as what it is.

afterEach(() => {
  $connectionsRegistry.set(null)
  $primaryGatewayRoute.set({ connectionId: null, mode: null })
  $cloudDialFailures.set({})
})

const cloudPrimary = () =>
  $connectionsRegistry.set({
    connections: [
      { cloudAccountId: 'acct', cloudMachineId: 'm1', id: 'night-owl', kind: 'remote', label: 'Night owl' }
    ],
    primary: 'night-owl'
  } as never)

it("parks only a Cloud primary's cold start; a real failure keeps its reason and never reads Connected", () => {
  cloudPrimary()

  for (const real of [
    'Hermes Cloud agent access lost',
    'This Hermes Cloud machine is stopped. Start it in Hermes Cloud, then try again.',
    'This Hermes needs an update',
    'The local Hermes gateway failed to start'
  ]) {
    expect(parkCloudPrimaryBoot(new Error(real), () => null)).toBe(false)
  }

  for (const coldStart of [
    'Timed out connecting to Hermes backend after 8000ms',
    'Could not reach the remote Hermes gateway while refreshing its WebSocket ticket. Try reconnecting.'
  ]) {
    expect(parkCloudPrimaryBoot(new Error(coldStart), () => null)).toBe(true)
  }

  // The user's own dial met a real failure: the machine reads as failed, not Connected.
  notePrimaryDialOutcome(
    new Error('This Hermes Cloud machine is stopped. Start it in Hermes Cloud, then try again.'),
    'night-owl'
  )
  const failed = Boolean($cloudDialFailures.get()['night-owl'])
  expect(failed).toBe(true)
  expect(machineState('night-owl', true, 'closed', null, { cloud: true, failed })).toBe('closed')
  expect(machineState('night-owl', false, 'idle', null, { cloud: true, failed })).toBe('error')
  // Its cold start (or a good dial) clears it: asleep is Connected again.
  notePrimaryDialOutcome(new Error('Timed out connecting to Hermes backend after 8000ms'), 'night-owl')
  expect($cloudDialFailures.get()['night-owl']).toBeUndefined()
  expect(machineState('night-owl', true, 'closed', null, { cloud: true, failed: false })).toBe('open')
})

// The user switched machines while the old route's dial was out: its late answer is not saved
// against the machine the window is on now.
it("a stale route's failure is never recorded against the current machine", () => {
  cloudPrimary()
  notePrimaryDialOutcome(
    new Error('This Hermes Cloud machine is stopped. Start it in Hermes Cloud, then try again.'),
    null
  )
  expect($cloudDialFailures.get()['night-owl']).toBeUndefined()
})

// A primary attempt's answer belongs to the Cloud row THAT attempt dialed (captured at its start),
// never to a Cloud secondary the user brought to the foreground meanwhile.
it("a primary attempt's failure lands on the row it dialed, not the foreground secondary", () => {
  $connectionsRegistry.set({
    connections: [
      { cloudAccountId: 'acct', cloudMachineId: 'm1', id: 'night-owl', kind: 'remote', label: 'Night owl' },
      { cloudAccountId: 'acct', cloudMachineId: 'm2', id: 'lark', kind: 'remote', label: 'Lark' }
    ],
    primary: 'night-owl'
  } as never)
  $connection.set({ connectionId: 'lark' } as never)
  notePrimaryDialOutcome(
    new Error('This Hermes Cloud machine is stopped. Start it in Hermes Cloud, then try again.'),
    'night-owl'
  )

  expect($cloudDialFailures.get()['night-owl']).toMatch(/is stopped/)
  expect($cloudDialFailures.get().lark).toBeUndefined()
  expect(retryUnlessWaitingOnUser('backoff', 'lark')).toBe('backoff')
  expect(retryUnlessWaitingOnUser('backoff', 'night-owl')).toBe('none')
  $connection.set(null)
})
