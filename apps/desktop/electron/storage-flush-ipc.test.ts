import { afterEach, expect, it, vi } from 'vitest'

const on = vi.hoisted(() => vi.fn())

vi.mock('electron', () => ({ ipcMain: { on } }))

import { registerStorageFlush } from './storage-flush-ipc'

afterEach(() => void vi.useRealTimers())

it('flushes the reporting window\'s session after the last write, at most once a second', () => {
  vi.useFakeTimers()
  registerStorageFlush()

  const report = on.mock.calls[0][1] as (event: unknown) => void
  let written = 0
  const flushed: number[] = []
  const session = { flushStorageData: () => void flushed.push(written) }

  // Typing for five seconds, one save every 400 ms.
  for (; written < 12; vi.advanceTimersByTime(400)) {
    written++
    report({ sender: { session } })
  }

  vi.runAllTimers()
  expect(flushed.at(-1)).toBe(written)
  expect(flushed.length).toBeLessThanOrEqual(5)
})
