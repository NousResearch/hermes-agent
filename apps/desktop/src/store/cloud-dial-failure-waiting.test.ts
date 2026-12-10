// @vitest-environment jsdom
import { afterEach, expect, it } from 'vitest'

import { UnservedProfileError } from '@/lib/browser-served-profiles'
import { CloudMachineAsleepError, CloudSignInRequiredError } from '@/lib/browser-transport'
import { $cloudDialFailures, noteCloudRowDialOutcome } from '@/store/cloud-dial-failure'
import { assertCloudMachineAwake } from '@/store/cloud-machine-sleep'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { $fleetRoster } from '@/store/fleet-roster'
import { machineRowFacts, machineState } from '@/store/machine-status'

// Only a REAL failure (stopped, access lost) makes a Cloud machine read failed. Asleep, waking,
// waiting on a sign-in or a profile the gateway does not serve all mean it is available: a sleeping
// secondary machine must keep reading Connected.

const setRoster = (value: unknown) => ($fleetRoster as unknown as { set: (v: unknown) => void }).set(value)

afterEach(() => {
  $connectionsRegistry.set(null)
  $cloudDialFailures.set({})
  setRoster(null)
})

const cloudRows = () =>
  $connectionsRegistry.set({
    connections: [
      { cloudAccountId: 'acct', cloudMachineId: 'm1', id: 'night-owl', kind: 'remote', label: 'Night owl' }
    ],
    primary: 'local'
  } as never)

it('asleep, waking, refused and unserved answers never record a failure; a sleeping secondary reads Connected', () => {
  cloudRows()

  for (const waiting of [
    new CloudMachineAsleepError('night-owl', 'Night owl'),
    new UnservedProfileError('default'),
    new CloudSignInRequiredError('night-owl', 'cloud_scope_required'),
    new Error('Passive read: Cloud machine "night-owl" is not confirmed awake'),
    new Error('Timed out connecting to Hermes backend after 8000ms'),
    new Error('Hermes gateway is not connected')
  ]) {
    expect(noteCloudRowDialOutcome('night-owl', waiting)).toBe(false)
    expect($cloudDialFailures.get()['night-owl']).toBeUndefined()
  }

  const facts = machineRowFacts('night-owl', $connectionsRegistry.get(), $cloudDialFailures.get())
  expect(machineState('night-owl', false, 'open', { sources: [] }, facts)).toBe('open')

  // A stopped machine, by contrast, is recorded with its reason.
  expect(
    noteCloudRowDialOutcome(
      'night-owl',
      new Error(
        "Error invoking remote method 'hermes:connection:for': Error: This Hermes Cloud machine is stopped. Start it in Hermes Cloud, then try again."
      )
    )
  ).toBe(true)
  expect($cloudDialFailures.get()['night-owl']).toBe(
    'This Hermes Cloud machine is stopped. Start it in Hermes Cloud, then try again.'
  )
})

// A focus nudge or a background poll never redials a machine whose user dial met a real failure,
// even while the roster still reports it reachable; only the user's next open does.
it('a background dial of a machine with a recorded real failure is refused with its reason', () => {
  cloudRows()
  setRoster({ sources: [{ connectionId: 'night-owl', kind: 'cloud', label: 'Night owl', reachable: true }] })
  $cloudDialFailures.set({
    'night-owl': 'This Hermes Cloud machine is stopped. Start it in Hermes Cloud, then try again.'
  })

  expect(() => assertCloudMachineAwake('night-owl', false)).toThrow(/is stopped/)
  expect(() => assertCloudMachineAwake('night-owl', true)).not.toThrow()
})
