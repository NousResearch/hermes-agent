// @vitest-environment jsdom
import { afterEach, expect, it, vi } from 'vitest'

import { probeMachineVersion } from './machine-versions'

afterEach(() => {
  Object.defineProperty(window, 'hermesDesktop', { configurable: true, value: undefined, writable: true })
})

// The request is what Electron main's registry dispatch reads: `passive` keeps it from opening an
// SSH tunnel, bootstrapping a remote dashboard or spawning a local child just to read a version.
it('a background version probe is passive contact; one the user waits on dials once, bounded (never a Cloud one)', async () => {
  const api = vi.fn().mockRejectedValue(new Error('no warm backend'))

  Object.defineProperty(window, 'hermesDesktop', { configurable: true, value: { api }, writable: true })

  await probeMachineVersion('studio', false, { sleep: () => Promise.resolve() })
  expect(api.mock.calls.length).toBeGreaterThan(1)
  expect(api.mock.calls.every(([request]) => request.connectionId === 'studio' && request.passive === true)).toBe(
    true
  )

  api.mockClear()
  await probeMachineVersion('studio', false, { interactive: true, sleep: () => Promise.resolve() })
  expect(api).toHaveBeenCalledTimes(1)
  expect(api.mock.calls[0][0]).toMatchObject({ connectionId: 'studio', timeoutMs: 8_000 })
  expect(api.mock.calls[0][0].passive).toBeUndefined()

  // Hermes Cloud updates its own machines: even Update all's click never wakes one to ask.
  api.mockClear()
  await probeMachineVersion('cloud-box', true, { interactive: true, sleep: () => Promise.resolve() })
  expect(api.mock.calls[0][0]).toMatchObject({ connectionId: 'cloud-box', passive: true })
})
