import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { existsSync, mkdtempSync, readFileSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { setTimeout as delay } from 'node:timers/promises'

import { test } from 'vitest'

import { realDescriptorHost, windowsGitBash } from '../electron/user-device/descriptor.ts'
import { runDeviceExec } from '../electron/user-device/executor.ts'
import { buildDeviceExecHost } from './build-device-exec-host.mjs'

test.skipIf(process.platform !== 'win32')('Git Bash descendants follow cancellation, not normal exit', async () => {
  const shell = windowsGitBash(realDescriptorHost({
    appVersion: 'test', hermesToolsDirs: [],
    findOnPath: name => execFileSync('where.exe', [name], { encoding: 'utf8' }).split(/\r?\n/)[0]
  }))
  assert.ok(shell, 'Git for Windows required')
  const dir = mkdtempSync(join(tmpdir(), 'device exec '))
  try {
    const host = buildDeviceExecHost({ distDir: dir })
    const run = command => runDeviceExec({
      shell, command, spawnCwd: dir, login: false, isWindows: true, timeoutMs: 10000,
      env: { SystemRoot: process.env.SystemRoot, PATH: process.env.PATH, HOME: dir, TEMP: dir, TMP: dir },
      stdin: 'hello world\n'
    }, host)
    // The intermediate subshell exits before cancellation. PID ancestry no longer
    // reaches its child. Check the eventual write, not just the exit code or stdout.
    const child = name => `( (echo ready > ${name}.ready; sleep 2; echo done > ${name}) & )`
    const running = run(`${child('cancelled')}; sleep 8; echo late`)
    try {
      for (let n = 0; n < 100 && !existsSync(join(dir, 'cancelled.ready')); n++) await delay(40)
      assert.ok(existsSync(join(dir, 'cancelled.ready')))
    } finally {
      running.cancel()
    }
    assert.equal((await running.done).exit_code, 130)
    const normal = await run(`read -r line; printf '%s' "$line"; ${child('normal')}; exit 7`).done
    assert.equal(normal.exit_code, 7)
    assert.equal(normal.output, 'hello world')
    await delay(2700)
    assert.equal(readFileSync(join(dir, 'normal'), 'utf8').trim(), 'done')
    assert.equal(existsSync(join(dir, 'cancelled')), false)
  } finally {
    rmSync(dir, { recursive: true, force: true })
  }
}, 30000)
