/**
 * Core: the desktop session ends while Hermes is working.
 *
 * A Linux shutdown announces itself through powerMonitor and a logout sends SIGTERM. Neither leaves anyone to answer
 * "Hermes is still working on 1 chat", so the app has to go at once, and the next launch must not call it a crash.
 */

import { spawn, spawnSync } from 'node:child_process'
import fs from 'node:fs'
import path from 'node:path'

import { type ElectronApplication, expect, test } from '@playwright/test'

import { resolveElectronBinary } from '../electron-binary'

import {
  coreAppEnv,
  createCoreSandbox,
  DESKTOP_ROOT,
  launchCoreApp,
  recordWebSockets,
  REPO_ROOT,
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
  'a logout': async app => {
    // The Wayland launcher passes its own copy of a signal on, so one can arrive while Hermes is quitting.
    await app.evaluate(({ app: hermes }) => void hermes.once('before-quit', () => process.kill(process.pid, 'SIGTERM')))
    app.process().kill('SIGTERM')
  }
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
      await expect(page.locator('[data-slot="aui_thread-viewport"]').filter({ visible: true }).first()).toContainText(
        'still'
      )

      const quitSteps = path.join(sandbox.userDataDir, 'quit-steps')
      await app.evaluate(({ app: hermes }, file) => {
        hermes.once('will-quit', () => process.getBuiltinModule('node:fs').writeFileSync(file, 'ran'))
      }, quitSteps)

      await endSession(app).catch(() => undefined)
      await expect
        .poll(() => electron.exitCode ?? electron.signalCode, { timeout: 30_000, message: 'Hermes closed by itself' })
        .toBe(0)
      expect(fs.existsSync(quitSteps), 'Hermes ran its normal quit steps').toBe(true)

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

const launcherSignals: Record<string, (launcher: number) => void> = {
  'SIGTERM to the Wayland launcher alone': launcher => process.kill(launcher, 'SIGTERM'),
  'SIGHUP to the Wayland launcher alone': launcher => process.kill(launcher, 'SIGHUP'),
  // A terminal signals its whole process group and the launcher passes its own copy on, so Hermes gets two.
  'one Ctrl-C in the terminal': launcher => process.kill(-launcher, 'SIGINT')
}

for (const [name, sendTo] of Object.entries(launcherSignals)) {
  test(`${name} closes Hermes normally`, async () => {
    test.skip(process.platform !== 'linux', 'only Linux starts Hermes through a launcher')
    const provider = await startScriptedProvider()
    const sandbox = createCoreSandbox('launcher-signal')
    writeProviderHome(sandbox.hermesHome, provider.url)
    const runState = path.join(sandbox.userDataDir, 'desktop-run-state.json')

    // A local Wayland display goes through the launcher; the X11 hint then opens Hermes on the test's own display.
    const launcher = spawn(
      resolveElectronBinary([DESKTOP_ROOT, REPO_ROOT]),
      [DESKTOP_ROOT, '--disable-gpu', '--no-sandbox'],
      {
        cwd: DESKTOP_ROOT,
        detached: true,
        env: coreAppEnv(sandbox, {
          ELECTRON_OZONE_PLATFORM_HINT: 'x11',
          SSH_CLIENT: '',
          SSH_CONNECTION: '',
          SSH_TTY: '',
          WAYLAND_DISPLAY: 'none',
          XDG_SESSION_TYPE: 'x11'
        }),
        stdio: 'ignore'
      }
    )

    // The launcher's child, by pid: Chromium overwrites the environment that sandboxProcesses() looks for.
    let hermes = 0

    const findHermes = () => {
      const args = ['-ww', '-o', 'pid=,args=', '--ppid', String(launcher.pid)]
      const children = spawnSync('ps', args, { encoding: 'utf8' }).stdout
      hermes = Number(/^ *(\d+) .* --ozone-platform=x11/m.exec(children)?.[1] ?? 0)

      return hermes
    }

    const open = () => {
      try {
        return process.kill(hermes, 0)
      } catch {
        return false
      }
    }

    try {
      await expect.poll(findHermes, { message: 'the launcher started Hermes' }).toBeGreaterThan(0)
      await expect.poll(() => fs.existsSync(runState), { message: 'Hermes is running' }).toBe(true)

      sendTo(launcher.pid!)
      await expect.poll(open, { timeout: 30_000, message: 'Hermes is still open' }).toBe(false)
      await expect.poll(() => launcher.exitCode, { message: 'the launcher reports how Hermes ended' }).toBe(0)
      expect(JSON.parse(fs.readFileSync(runState, 'utf8')).state).toBe('clean')
    } finally {
      launcher.kill('SIGKILL')

      if (hermes && open()) {
        process.kill(hermes, 'SIGKILL')
      }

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
