import assert from 'node:assert/strict'
import { mkdir, mkdtemp, rm, utimes, writeFile } from 'node:fs/promises'
import os from 'node:os'
import path from 'node:path'

import { test, vi } from 'vitest'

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

test.runIf(process.platform === 'linux')(
  'an update that stops getting anywhere ends the wait as a failure, a long one that keeps logging does not',
  async () => {
    const home = await mkdtemp(path.join(os.tmpdir(), 'hermes-stalled-'))
    const log = path.join(home, 'logs/hermes-update.log')
    const ssh = shellSshDouble()
    const minutesAgo = (minutes: number) => Math.floor(Date.now() / 1000) - minutes * 60

    const refusal = async (machine: string, hermesHome?: string) => {
      const refused = await sshBootstrapFailure({ hermesHome, updateRunning: true }, ssh, machine)
      const status = await answerUpdateStatus(STATUS, Promise.reject(refused))

      return {
        exit: status.exit_code,
        lines: status.lines,
        running: status.running,
        startWaits: startFailureProgress(refused.message, null).running,
        updating: updatingMachine(refused)
      }
    }

    const waiting = (machine: string, lines: string[]) => ({
      exit: null,
      lines,
      running: true,
      startWaits: true,
      updating: machine
    })
    const failed = (lines: string[]) => ({ exit: 1, lines, running: false, startWaits: false, updating: null })

    try {
      await mkdir(path.join(home, 'logs'))
      await writeFile(path.join(home, '.hermes-update-in-progress'), `${process.pid}\n${minutesAgo(50)}\n`)
      await writeFile(log, 'Building\n')
      assert.deepEqual(await refusal('studio', home), waiting('studio', ['Building']))

      // The updater is alive and holds the marker, but its log stopped: no surface waits on, not even a fresh start.
      await utimes(log, minutesAgo(20), minutesAgo(20))
      assert.deepEqual(await refusal('studio', home), failed(['Building']))

      await writeFile(log, 'Building\nDone\n')
      assert.deepEqual(await refusal('studio', home), waiting('studio', ['Building', 'Done']))

      // No readable log (Windows): only the overall bound ends it.
      vi.useFakeTimers({ toFake: ['Date'] })

      for (let minute = 0; minute < 60; minute += 5) {
        assert.deepEqual(await refusal('winbox'), waiting('winbox', []))
        vi.setSystemTime(Date.now() + 5 * 60_000)
      }

      assert.deepEqual(await refusal('winbox'), failed([]))
    } finally {
      vi.useRealTimers()
      await rm(home, { force: true, recursive: true })
    }
  }
)
