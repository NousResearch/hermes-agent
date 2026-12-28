import assert from 'node:assert/strict'
import { mkdir, mkdtemp, rm, writeFile } from 'node:fs/promises'
import os from 'node:os'
import path from 'node:path'

import { test } from 'vitest'

import { updatingMachine } from '../../shared/src/machine-updating'

import { assertRemoteInstallUpdateClear } from './remote-lifecycle'
import { shellSshDouble } from './remote-ssh-exec.test-helpers'
import { answerUpdateStatus, sshBootstrapFailure, startFailureProgress } from './ssh-machine-updating'

const ACTION = '21a10c630cf9a8fea482763ebda0a0e5'
const STATUS = { path: `/api/actions/hermes-update/status?lines=2000&action_id=${ACTION}` }

// The real gate and progress programs, run locally: only the SSH hop is left out.
test.runIf(process.platform === 'linux')(
  'a dial refused by a running update names the machine and still answers the update status poll',
  async () => {
    const home = await mkdtemp(path.join(os.tmpdir(), 'hermes-updating-'))
    const marker = path.join(home, '.hermes-update-in-progress')
    const ssh = shellSshDouble()

    const dial = () =>
      assertRemoteInstallUpdateClear(ssh, home).then(
        () => assert.fail('the gate let the dial through'),
        (error: unknown) => sshBootstrapFailure(error, ssh, 'studio')
      )

    try {
      await mkdir(path.join(home, 'logs'))
      await writeFile(marker, `${process.pid}\n${Math.floor(Date.now() / 1000)}\n`)
      await writeFile(
        path.join(home, 'logs/hermes-update.log'),
        `=== hermes-update started 2026-12-25 14:30:53 ${ACTION} ===\n→ Building the web UI… ✓\n`
      )
      await writeFile(path.join(home, 'logs/hermes-update.action_id'), ACTION)

      const refused = await dial()
      const status = await answerUpdateStatus(STATUS, Promise.reject(refused))

      assert.equal(updatingMachine(refused), 'studio')
      assert.equal(status?.running, true)
      assert.equal(status?.update_marker_held, true)
      assert.equal(status?.action_id, ACTION)
      assert.equal(status?.lines.at(-1), '→ Building the web UI… ✓')
      await assert.rejects(answerUpdateStatus({ method: 'POST', path: '/api/hermes/update' }, Promise.reject(refused)))
      // Startup waits for it: no failed-boot screen.
      assert.equal(startFailureProgress(refused.message, null).error, null)

      // A marker nobody can judge proves no update: that refusal keeps its own words.
      await writeFile(marker, 'garbage')
      const unreadable = await dial()

      assert.match(unreadable.message, /unreadable, malformed/)
      await assert.rejects(answerUpdateStatus(STATUS, Promise.reject(unreadable)), /unreadable, malformed/)
      assert.equal(startFailureProgress(unreadable.message, null).phase, 'backend.error')
    } finally {
      await rm(home, { force: true, recursive: true })
    }
  }
)
