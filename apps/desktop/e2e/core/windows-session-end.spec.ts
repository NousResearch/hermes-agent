/**
 * Core: Windows shuts down, restarts or signs out while Hermes is open (#173074).
 *
 * Windows sends each window WM_QUERYENDSESSION, then WM_ENDSESSION, and may end the process as soon as that returns.
 * Electron emits no `before-quit` for it. The run has to be marked clean by then, or the next launch says Hermes did
 * not close normally; a process ended without those messages stays marked running. Runs in the Windows Desktop lane
 * (.github/workflows/windows-desktop-attach-e2e.yml).
 */

import { spawnSync } from 'node:child_process'
import fs from 'node:fs'
import path from 'node:path'

import { type ElectronApplication, expect, test } from '@playwright/test'

import {
  coreAppEnv,
  createCoreSandbox,
  launchCoreApp,
  sandboxProcesses,
  stopSandboxGateway,
  waitForInteractive,
  writeProviderHome
} from './harness'
import { listProcesses } from './process-census'
import { startScriptedProvider } from './provider'

// WM_QUERYENDSESSION = 0x11, WM_ENDSESSION = 0x16; wParam 1: the session really ends; lParam 0: shutdown or restart.
const END_SESSION_PS = (hwnd: string) => `
$ErrorActionPreference = 'Stop'
Add-Type -Namespace Hermes -Name Win -MemberDefinition @'
[DllImport("user32.dll", SetLastError = true)]
public static extern IntPtr SendMessageTimeout(IntPtr hWnd, uint msg, UIntPtr wParam, IntPtr lParam, uint flags, uint timeout, out UIntPtr result);
'@
$answer = [UIntPtr]::Zero
foreach ($step in @(@(0x11, 0), @(0x16, 1))) {
  $sent = [Hermes.Win]::SendMessageTimeout([IntPtr]${hwnd}, $step[0], [UIntPtr][uint32]$step[1], [IntPtr]::Zero, 2, 5000, [ref]$answer)
  if ($sent -eq [IntPtr]::Zero) { throw "message $($step[0]) was not handled" }
}
`

async function endSession(app: ElectronApplication): Promise<void> {
  const hwnd = await app.evaluate(({ BrowserWindow }) =>
    BrowserWindow.getAllWindows()[0].getNativeWindowHandle().readBigUInt64LE().toString()
  )

  const sent = spawnSync('powershell.exe', ['-NoProfile', '-NonInteractive', '-Command', END_SESSION_PS(hwnd)], {
    encoding: 'utf8',
    timeout: 60_000
  })

  expect(sent.status, sent.stderr).toBe(0)
}

/** What a killed app leaves running: its children (Windows keeps a dead parent's id) and whatever names its sandbox. */
function appProcesses(electronPid: number, sandboxRoot: string) {
  const all = listProcesses()
  const tree = new Set([electronPid])

  for (let size = 0; size !== tree.size; ) {
    size = tree.size
    all.filter(proc => tree.has(proc.ppid)).forEach(proc => tree.add(proc.pid))
  }

  return all.filter(proc => proc.pid !== process.pid && (tree.has(proc.pid) || proc.cmdline.includes(sandboxRoot)))
}

for (const [name, end, state] of [
  ['a Windows shutdown', endSession, 'clean'],
  ['a killed process', async () => undefined, 'running']
] as const) {
  test(`${name} leaves the run marked ${state}`, async () => {
    test.skip(process.platform !== 'win32', 'only Windows ends a session with window messages')
    const provider = await startScriptedProvider()
    const sandbox = createCoreSandbox('windows-session-end')
    writeProviderHome(sandbox.hermesHome, provider.url)
    const { app, page } = await launchCoreApp(coreAppEnv(sandbox))
    const electron = app.process()

    try {
      await waitForInteractive(app, page)
      await end(app)
      electron.kill('SIGKILL')
      await expect.poll(() => electron.exitCode ?? electron.signalCode, { timeout: 30_000 }).not.toBeNull()

      const runState = JSON.parse(fs.readFileSync(path.join(sandbox.userDataDir, 'desktop-run-state.json'), 'utf8'))
      expect(runState.state).toBe(state)
    } finally {
      electron.kill('SIGKILL')
      stopSandboxGateway(sandbox, { interrupt: true })
      const left = [...sandboxProcesses(sandbox), ...appProcesses(electron.pid!, sandbox.root)]

      for (const proc of left) {
        try {
          process.kill(proc.pid, 'SIGKILL')
        } catch {
          /* already gone */
        }
      }

      console.log(`${name}: ended after the app: ${JSON.stringify(left.map(proc => proc.cmdline.slice(0, 160)))}`)
      await provider.close()
      sandbox.cleanup()
    }
  })
}
