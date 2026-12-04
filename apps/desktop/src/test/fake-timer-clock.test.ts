import { afterEach, expect, it, vi } from 'vitest'

// Vitest binds its worker-wide fake clock on the first `vi` timer call; vitest.setup.ts makes that
// call before any file can stub `setTimeout`. Kept alone in its file: on a regressed setup this is
// red when the file is the first to touch timers in its worker (always so when run by itself).
afterEach(() => {
  vi.useRealTimers()
  vi.unstubAllGlobals()
})

it('keeps fake timers on Node timer objects after a file stubbed setTimeout with numeric handles', () => {
  // hermes-bots files stub setTimeout to return 0 while vitest may first build its worker clock.
  vi.stubGlobal('setTimeout', () => 0)
  vi.isFakeTimers()
  vi.unstubAllGlobals()

  vi.useFakeTimers()
  const handle: unknown = setTimeout(() => undefined, 1_000)

  expect(typeof handle).toBe('object')
  expect(typeof (handle as { unref?: unknown }).unref).toBe('function')
})
