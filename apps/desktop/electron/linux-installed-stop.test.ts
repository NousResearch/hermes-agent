import { spawn } from 'node:child_process'
import { once } from 'node:events'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import { expect, it, vi } from 'vitest'

import { stopInstalledLinuxApp } from './bundle-process-handoff'

const RUNNING_APP = `
  process.on('SIGINT', () => process.exit(10))
  process.on('SIGTERM', () => process.exit(20))
  setInterval(() => {}, 1000)
  console.log('up')
`

// SIGTERM means the session is ending, so Hermes would drop a running chat without asking.
it.skipIf(process.platform === 'win32')('an upgrade asks the running Hermes to quit like a user would', async () => {
  const userDataDir = fs.mkdtempSync(path.join(os.tmpdir(), 'installed-stop-'))
  const running = spawn(process.execPath, ['-e', RUNNING_APP], { stdio: ['ignore', 'pipe', 'inherit'] })
  const exited = once(running, 'exit')

  try {
    await once(running.stdout, 'data')
    fs.symlinkSync(`host-${running.pid}`, path.join(userDataDir, 'SingletonLock'))

    await expect(stopInstalledLinuxApp(userDataDir, { version: '1.0.0' } as never, vi.fn())).resolves.toEqual({
      stopped: true
    })
    expect(await exited).toEqual([10, null])
  } finally {
    running.kill('SIGKILL')
    fs.rmSync(userDataDir, { force: true, recursive: true })
  }
})
