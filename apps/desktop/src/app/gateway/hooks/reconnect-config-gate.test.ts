import { expect, it } from 'vitest'

import { createReconnectConfigGate, SAME_PROCESS_BLIP_MS } from './reconnect-config-gate'

function gateAt(clock: { t: number }) {
  const gate = createReconnectConfigGate(() => clock.t)
  gate.noteReady('proc-1')

  return gate
}

it('re-reads the config after a long outage even when the server process is unchanged', async () => {
  const clock = { t: 0 }
  const gate = gateAt(clock)

  gate.noteLost()
  clock.t = SAME_PROCESS_BLIP_MS
  const stale = gate.beginDial()
  gate.noteReady('proc-1')

  expect(await stale(1_000)).toBe(true)
})

it('re-reads the config when the redial never advertises its process', async () => {
  const clock = { t: 0 }
  const gate = gateAt(clock)

  gate.noteLost()
  const stale = gate.beginDial()
  gate.noteReady(undefined)

  expect(await stale(1_000)).toBe(true)
})
