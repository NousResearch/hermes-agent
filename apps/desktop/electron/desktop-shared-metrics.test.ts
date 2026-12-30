import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import { afterAll, beforeEach, expect, test, vi } from 'vitest'

const handlers = new Map<string, (...args: unknown[]) => unknown>()
const userData = fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-desktop-metrics-'))
const sent: string[] = []

vi.mock('electron', () => ({
  app: { getPath: () => userData, getVersion: () => '1.0.0' },
  BrowserWindow: {
    getAllWindows: () => [
      { isDestroyed: () => true, webContents: { isDestroyed: () => false, send: () => sent.push('closed window') } },
      { isDestroyed: () => false, webContents: { isDestroyed: () => true, send: () => sent.push('closed renderer') } },
      {
        isDestroyed: () => false,
        webContents: { isDestroyed: () => false, send: (channel: string) => sent.push(channel) }
      }
    ]
  },
  ipcMain: {
    handle: (channel: string, fn: (...args: unknown[]) => unknown) => {
      handlers.set(channel, fn)
    }
  }
}))

vi.mock('./install-stamp', () => ({ INSTALL_STAMP: { commitDate: 1_700_000_000 } }))

const { registerDesktopSharedMetrics } = await import('./desktop-shared-metrics')

beforeEach(() => {
  sent.length = 0
  fs.rmSync(userData, { recursive: true, force: true })
  fs.mkdirSync(userData, { recursive: true })
})

afterAll(() => fs.rmSync(userData, { recursive: true, force: true }))

const strategy = (mechanism: string) => ({ mechanism, apply: async () => ({ ok: true, handedOff: false }) }) as never

test('a packaged apply is reported once through the renderer IPC; a checkout hand-off never is', async () => {
  const metrics = registerDesktopSharedMetrics()

  await metrics.trackUpdateApply(null, strategy('checkout'))
  expect(handlers.get('hermes:updates:metric:take')!({})).toBeNull()

  await metrics.trackUpdateApply(strategy('electron-updater'), strategy('electron-updater'))
  expect(sent).toEqual(['hermes:updates:metric:pending'])
  expect(handlers.get('hermes:updates:metric:take')!({})).toMatchObject({
    mechanism: 'electron-updater',
    outcome: 'noop',
    from_commit_date: 1_700_000_000
  })
})

test('a packaged apply reports the step its strategy reached, and a checkout is handed no step callback', async () => {
  const metrics = registerDesktopSharedMetrics()
  const seen: unknown[] = []

  const failing = (mechanism: string) =>
    ({
      mechanism,
      apply: async (opts?: { onStep?: (step: 'install') => void }) => {
        seen.push(typeof opts?.onStep)
        opts?.onStep?.('install')
        throw new Error('no')
      }
    }) as never

  await expect(metrics.trackUpdateApply(null, failing('checkout'))).rejects.toThrow('no')
  await expect(metrics.trackUpdateApply(failing('microsoft-store'), failing('microsoft-store'))).rejects.toThrow('no')
  expect(seen).toEqual(['undefined', 'function'])
  expect(handlers.get('hermes:updates:metric:take')!({})).toMatchObject({
    failed_stage: 'apply',
    failure_class: 'unknown'
  })
})
