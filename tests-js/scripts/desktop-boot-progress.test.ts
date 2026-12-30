import { afterEach, beforeEach, expect, test, vi } from 'vitest'

import { type BootReport, SplashVerdictError, whileBootAdvances } from './desktop-chat-smoke.ts'

const BUDGET = { stallMs: 120_000, maxMs: 300_000 }

beforeEach((): void => { vi.useFakeTimers() })
afterEach((): void => { vi.useRealTimers() })

/** Replays boot steps as [second reached, phase, progress]; the chat opens at `readyAt`. */
async function launch(steps: [number, string, number][], readyAt: number): Promise<{ outcome: string; seconds: number }> {
  const startedAt = Date.now()
  const elapsed = (): number => (Date.now() - startedAt) / 1000

  const readBoot = async (): Promise<BootReport | null> => {
    const [, phase, progress] = steps.filter(([at]): boolean => at <= elapsed()).at(-1)!

    return { phase, progress, error: null }
  }

  // Like Playwright's poll, a timed-out attempt gives up just before its timeout.
  const chatReady = (timeoutMs: number): Promise<string> => new Promise((resolve, reject): void => {
    const left = readyAt * 1000 - (Date.now() - startedAt)
    setTimeout((): void => { left <= timeoutMs ? resolve('ready') : reject(new Error('composer not interactable')) }, left <= timeoutMs ? left : timeoutMs - 900)
  })

  let seconds = 0

  const run = whileBootAdvances(chatReady, readBoot, BUDGET)
    .catch((error: Error): string => error.message)
    .finally((): void => { seconds = elapsed() })

  await vi.advanceTimersByTimeAsync(1_000_000)

  return { outcome: await run, seconds }
}

test('a slow first launch whose boot keeps advancing is waited for', async (): Promise<void> => {
  // Nightly 51269127578: plugins took 61 s, the gateway was still starting at 120 s.
  const slow = await launch([[0, 'backend.default-plugins', 45], [61, 'backend.starting', 55], [130, 'backend.ready', 94]], 150)

  expect(slow).toEqual({ outcome: 'ready', seconds: 150 })
})

test('a boot that stops advancing fails one stall budget later, and no boot outlives the cap', async (): Promise<void> => {
  const hung = await launch([[0, 'backend.default-plugins', 45]], Infinity)
  expect(hung.outcome).toContain('composer not interactable')
  expect(hung.outcome).toContain('phase=backend.default-plugins')
  expect(hung.seconds).toBeCloseTo(119.1)

  // The gateway is ready but the loading screen never lifts.
  const stuckScreen = await launch([[0, 'backend.starting', 55], [30, 'backend.ready', 94]], Infinity)
  expect(stuckScreen.seconds).toBeGreaterThanOrEqual(149)
  expect(stuckScreen.seconds).toBeLessThan(155)

  const creeping = await launch(Array.from({ length: 90 }, (_, i): [number, string, number] => [i * 10, 'backend.starting', i]), Infinity)
  expect(creeping.seconds).toBeCloseTo(299.1)

  // A forbidden splash found just before the deadline is final, even while the boot advances.
  let attempts = 0
  let progress = 0

  const forbidden = whileBootAdvances((timeoutMs): Promise<string> => new Promise((_, reject): void => {
    attempts += 1
    setTimeout((): void => { reject(new Error('not interactable', { cause: new SplashVerdictError('splash') })) }, timeoutMs - 900)
  }), async (): Promise<BootReport> => ({ phase: 'backend.starting', progress: progress++, error: null }), BUDGET)
    .catch((error: Error): string => error.message)

  await vi.advanceTimersByTimeAsync(400_000)
  expect(await forbidden).toContain('not interactable')
  expect(attempts).toBe(1)
})
