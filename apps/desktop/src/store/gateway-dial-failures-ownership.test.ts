// @vitest-environment jsdom
import { afterEach, expect, it } from 'vitest'

import { $cloudDialFailures } from '@/store/cloud-dial-failure'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { noteSecondaryCloudOutcome } from '@/store/gateway-dial-failures'
import { gatewayState } from '@/store/gateway-registry-state'

// A connection edit replaced a secondary entry while its old dial was out: the old entry's late
// failure must not undo the repair by recording against the same connection.

afterEach(() => {
  $connectionsRegistry.set(null)
  $cloudDialFailures.set({})
  gatewayState().secondaries.delete('conn:night-owl::default')
})

it("a replaced secondary's late answer is never recorded", () => {
  $connectionsRegistry.set({
    connections: [
      { cloudAccountId: 'acct', cloudMachineId: 'm1', id: 'night-owl', kind: 'remote', label: 'Night owl' }
    ],
    primary: 'local'
  } as never)
  const stopped = new Error('This Hermes Cloud machine is stopped. Start it in Hermes Cloud, then try again.')
  const old = { connectionId: 'night-owl', scope: 'conn:night-owl::default' }
  const replacement = { connectionId: 'night-owl', scope: 'conn:night-owl::default' }
  gatewayState().secondaries.set(replacement.scope, replacement as never)

  expect(noteSecondaryCloudOutcome(old as never, stopped)).toBe(false)
  expect($cloudDialFailures.get()['night-owl']).toBeUndefined()

  expect(noteSecondaryCloudOutcome(replacement as never, stopped)).toBe(true)
  expect($cloudDialFailures.get()['night-owl']).toMatch(/is stopped/)
})
