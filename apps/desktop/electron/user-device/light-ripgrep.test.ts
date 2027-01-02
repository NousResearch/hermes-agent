import { mkdtempSync, rmSync, symlinkSync } from 'node:fs'
import { tmpdir } from 'node:os'
import path from 'node:path'

import { expect, it } from 'vitest'

import { runDeviceExec, setDeviceRipgrep } from './executor'

it.skipIf(process.platform === 'win32')(
  'binds only the approved executable despite a session PATH snapshot',
  async () => {
    const dir = mkdtempSync(path.join(tmpdir(), "rg's private dir-"))
    const file = path.join(dir, 'rg')
    const env = { HOME: dir, PATH: '/nonexistent' }
    const spec = {
      command: `export PATH=/nonexistent; rg -c 'printf %s "$1"' _ 'a b'`,
      env,
      isWindows: false,
      login: false,
      shell: '/bin/bash',
      spawnCwd: dir,
      timeoutMs: 5000
    }
    try {
      symlinkSync('/bin/bash', file)
      expect((await runDeviceExec(spec).done).exit_code).toBe(127)
      setDeviceRipgrep(() => file)
      expect(await runDeviceExec(spec).done).toMatchObject({ exit_code: 0, output: 'a b' })
      setDeviceRipgrep(() => null)
      expect((await runDeviceExec(spec).done).exit_code).toBe(127)
      expect(env.PATH).toBe('/nonexistent')
    } finally {
      setDeviceRipgrep(undefined)
      rmSync(dir, { recursive: true, force: true })
    }
  }
)
