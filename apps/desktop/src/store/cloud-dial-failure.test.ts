// @vitest-environment jsdom
import { afterEach, expect, it } from 'vitest'

import { $cloudDialFailures, noteCloudRowDialOutcome } from '@/store/cloud-dial-failure'
import { $connectionsRegistry } from '@/store/connection-registry-state'

// A secondary socket's dial of a Cloud machine (an agent opened on a machine that is not the
// window's own) records its real failure like the window's own dial does, so the sidebar reads it
// failed, not Connected, and that dial waits on the user. A cold start or a hand-added row does not.

afterEach(() => {
  $connectionsRegistry.set(null)
  $cloudDialFailures.set({})
})

it("records a Cloud row's real failure from any dial, never a cold start or a non-Cloud row", () => {
  $connectionsRegistry.set({
    connections: [
      { cloudAccountId: 'acct', cloudMachineId: 'm1', id: 'night-owl', kind: 'remote', label: 'Night owl' },
      { id: 'box', kind: 'remote', label: 'Box' }
    ],
    primary: 'local'
  } as never)
  const stopped = new Error('This Hermes Cloud machine is stopped. Start it in Hermes Cloud, then try again.')

  expect(noteCloudRowDialOutcome('night-owl', stopped)).toBe(true)
  expect($cloudDialFailures.get()['night-owl']).toMatch(/is stopped/)
  expect(noteCloudRowDialOutcome('box', stopped)).toBe(false)
  expect($cloudDialFailures.get().box).toBeUndefined()

  expect(noteCloudRowDialOutcome('night-owl', new Error('Timed out connecting to Hermes backend after 8000ms'))).toBe(
    false
  )
  expect($cloudDialFailures.get()['night-owl']).toBeUndefined()
})
