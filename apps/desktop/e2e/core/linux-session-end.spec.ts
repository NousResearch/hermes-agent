/**
 * Core: the desktop session ends while Hermes is working.
 *
 * A Linux shutdown announces itself through powerMonitor and a logout sends SIGTERM. Neither leaves anyone to answer
 * "Hermes is still working on 1 chat", so the app has to go at once, and the next launch must not call it a crash.
 */

import fs from 'node:fs'
import path from 'node:path'

import { type ElectronApplication, expect, test } from '@playwright/test'

import {
  coreAppEnv,
  createCoreSandbox,
  launchCoreApp,
  recordWebSockets,
  sandboxProcesses,
  send,
  stopSandboxGateway,
  waitForInteractive,
  writeProviderHome
} from './harness'
import { gate, startScriptedProvider } from './provider'

const endings: Record<string, (app: ElectronApplication) => Promise<unknown>> = {
  'a system shutdown': app =>
    app.evaluate(({ powerMonitor }) => void powerMonitor.emit('shutdown', { preventDefault: () => undefined })),
  'a logout': async app => app.process().kill('SIGTERM')
}

for (const [ending, endSession] of Object.entries(endings)) {
  test(`${ending} mid-reply closes Hermes without asking, and the next launch reports no crash`, async () => {
    test.skip(process.platform !== 'linux', 'macOS and Windows end a session through their own quit events')
    const marker = `U1-${Math.random().toString(36).slice(2, 8).padEnd(6, 'q')}`
    const hold = gate()
    const provider = await startScriptedProvider()
    const sandbox = createCoreSandbox('session-end')
    writeProviderHome(sandbox.hermesHome, provider.url)
    const { app, page } = await launchCoreApp(coreAppEnv(sandbox, { HERMES_DESKTOP_SKIP_QUIT_CONFIRM: '0' }))
    const electron = app.process()

    try {
      const ws = recordWebSockets(page)
      await waitForInteractive(app, page)
      provider.script(marker, [{ text: ['still ', 'working'], holdAfterFirstChunk: hold }])
      await send(page, `${marker} take your time`, 'Enter', ws)
      await provider.streamStarted(marker)
      await expect(page.locator('[data-slot="aui_thread-viewport"]').filter({ visible: true }).first()).toContainText('still')

      await endSession(app).catch(() => undefined)
      await expect
        .poll(() => electron.exitCode ?? electron.signalCode, { timeout: 30_000, message: 'Hermes closed by itself' })
        .not.toBeNull()

      const runState = JSON.parse(fs.readFileSync(path.join(sandbox.userDataDir, 'desktop-run-state.json'), 'utf8'))
      expect(runState.state).toBe('clean')
    } finally {
      hold.open()
      electron.kill('SIGKILL')
      stopSandboxGateway(sandbox, { interrupt: true })

      for (const proc of sandboxProcesses(sandbox)) {
        try {
          process.kill(proc.pid, 'SIGKILL')
        } catch {
          /* already gone */
        }
      }

      await provider.close()
      sandbox.cleanup()
    }
  })
}
