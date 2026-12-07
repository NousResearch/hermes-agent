// @vitest-environment jsdom
import { afterEach, expect, it } from 'vitest'

import { notePrimaryDialOutcome, parkCloudPrimaryBoot } from '@/app/gateway/hooks/cloud-primary'
import { $cloudDialFailures } from '@/store/cloud-dial-failure'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { $primaryGatewayRoute } from '@/store/gateway-primary-route'
import { machineState } from '@/store/machine-status'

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
  notePrimaryDialOutcome(new Error('This Hermes Cloud machine is stopped. Start it in Hermes Cloud, then try again.'))
  const failed = Boolean($cloudDialFailures.get()['night-owl'])
  expect(failed).toBe(true)
  expect(machineState('night-owl', true, 'closed', null, true, failed)).toBe('closed')
  expect(machineState('night-owl', false, 'idle', null, true, failed)).toBe('error')
  // Its cold start (or a good dial) clears it: asleep is Connected again.
  notePrimaryDialOutcome(new Error('Timed out connecting to Hermes backend after 8000ms'))
  expect($cloudDialFailures.get()['night-owl']).toBeUndefined()
  expect(machineState('night-owl', true, 'closed', null, true)).toBe('open')
})
