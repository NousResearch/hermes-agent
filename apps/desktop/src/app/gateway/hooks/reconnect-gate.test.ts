import { expect, it, vi } from 'vitest'

import { createReconnectGate, SAME_PROCESS_BLIP_MS } from './reconnect-gate'

async function configReads(outageMs: number, nextEpoch: unknown) {
  const clock = { t: 0 }
  const gate = createReconnectGate(() => clock.t)
  const refresh = vi.fn(async () => undefined)
  gate.noteReady('proc-1')

  gate.noteLost()
  clock.t = outageMs
  const refreshIfStale = gate.beginDial()
  gate.noteReady(nextEpoch)
  await refreshIfStale(1_000, refresh)

  return refresh.mock.calls.length
}

it('re-reads the config after a long outage even when the server process is unchanged', async () => {
  expect(await configReads(SAME_PROCESS_BLIP_MS, 'proc-1')).toBe(1)
})

it('re-reads the config when the redial never advertises its process', async () => {
  expect(await configReads(0, undefined)).toBe(1)
})

it('a same-process blip still re-reads the config once, after the redial, coalescing repeats', async () => {
  vi.useFakeTimers()
  const gate = createReconnectGate(() => 0)
  const refresh = vi.fn(async () => undefined)
  gate.noteReady('proc-1')

  // Two short blips back to back: replay_epoch names the stream, not the config revision.
  for (let i = 0; i < 2; i += 1) {
    gate.noteLost()
    const refreshIfStale = gate.beginDial()
    gate.noteReady('proc-1')
    await refreshIfStale(1_000, refresh)
  }

  expect(refresh).not.toHaveBeenCalled()
  await vi.runAllTimersAsync()
  expect(refresh).toHaveBeenCalledOnce()
  vi.useRealTimers()
})

it('skips the re-probe once after a server 1011, never when forced', async () => {
  const gate = createReconnectGate()
  const probe = vi.fn(async () => undefined)

  gate.noteLost(1011)
  await gate.reprobe(false, probe)
  await gate.reprobe(false, probe)
  expect(probe).toHaveBeenCalledTimes(1)

  gate.noteLost(1011)
  await gate.reprobe(true, probe)
  expect(probe).toHaveBeenCalledTimes(2)
})
