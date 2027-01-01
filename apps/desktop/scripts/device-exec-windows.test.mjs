import assert from 'node:assert/strict'
import { existsSync, readFileSync } from 'node:fs'
import { join } from 'node:path'
import { setTimeout as delay } from 'node:timers/promises'

import { test } from 'vitest'

import { runHere, thisComputer } from '../electron/user-device/exec.test-helpers.ts'

test.skipIf(!thisComputer.isWindows)('Git Bash descendants follow cancellation, not normal exit', async () => {
  const dir = thisComputer.spawnCwd
  const run = command => runHere({ ...thisComputer, command, login: false, stdin: 'hello world\n', timeoutMs: 10000 })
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
}, 30000)
