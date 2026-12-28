import assert from 'node:assert/strict'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import { afterEach, test, vi } from 'vitest'

import { createFirstRunSetupGate } from './first-run-setup-gate'
import { runPrimaryBackendStartup } from './primary-backend-startup'
import { chooseUpdaterArgs } from './windows-hermes-path'

// PROBE_TIMEOUT_MS is read from HERMES_PROBE_TIMEOUT_MS at module load, so each
// test loads a fresh resolver with a short budget instead of waiting 2 x 15 s.
async function loadResolver() {
  vi.stubEnv('HERMES_PROBE_TIMEOUT_MS', '150')
  vi.resetModules()

  return (await import('./source-backend')).resolveSourceInstallationBackend
}

afterEach(() => {
  vi.unstubAllEnvs()
})

/** A structurally complete install whose staged launcher runs `body` and counts its runs. */
function makeInstall(body: string): { root: string; runs: () => number } {
  const temp: string = fs.mkdtempSync(path.join(os.tmpdir(), 'desktop-probe-'))
  const root: string = path.join(temp, 'hermes-agent')
  const counter: string = path.join(temp, 'runs')
  const launcher: string = path.join(root, '.hermes', 'bin', 'hermes')

  fs.mkdirSync(path.join(root, 'hermes_cli'), { recursive: true })
  fs.writeFileSync(path.join(root, 'hermes_cli', 'main.py'), '')
  fs.mkdirSync(path.dirname(launcher), { recursive: true })
  fs.writeFileSync(launcher, `#!/bin/sh\necho run >> "${counter}"\n${body}\n`, { mode: 0o755 })

  return {
    root,
    runs: () => (fs.existsSync(counter) ? fs.readFileSync(counter, 'utf8').split('\n').filter(Boolean).length : 0)
  }
}

// #79087: a healthy install whose `--version` outlasts the budget (busy machine,
// event-loop stall, slow update check) was resolved as "not installed" and the
// boot parked on the first-run card offering to install over it. Drives the boot
// rung's options through the real startup orchestration and first-run gate.
test.skipIf(process.platform === 'win32')(
  'a slow launcher boots the existing install; a failing one still reaches first-run setup',
  async () => {
    const resolve = await loadResolver()

    const boot = async (root: string) => {
      const prompts: string[] = []
      const gate = createFirstRunSetupGate({ promptChoice: b => prompts.push(String(b.kind)), stuckAfterMs: 0 })
      const log = vi.fn()

      const backend = (await resolve(root, ['serve'], { onProbeTimeout: 'accept', log })) ?? {
        kind: 'bootstrap-needed'
      }

      const started = runPrimaryBackendStartup({
        assertCurrentAttempt: () => {},
        connectRemote: async () => assert.fail('no remote is configured'),
        ensureLocalRuntime: async (b: typeof backend) => b,
        prepareLocalBackend: () => backend,
        resolveRemote: async () => null,
        waitForDecision: gate.wait,
        waitForLocalStart: async () => {}
      })

      // A parked gate never settles; observe the prompt instead of awaiting it.
      const outcome = await Promise.race([started, new Promise(r => setImmediate(() => r('parked')))])

      return { log, outcome, prompts }
    }

    const slow = makeInstall('sleep 30')
    const slowBoot = await boot(slow.root)

    assert.deepEqual(slowBoot.prompts, [], 'a timed-out probe must not show first-run setup')
    assert.equal((slowBoot.outcome as { kind: string }).kind, 'local')
    assert.equal(slow.runs(), 2, 'one probe plus its single timeout retry')
    assert.match(String(slowBoot.log.mock.calls[0]?.[0]), /timed out/)

    const broken = makeInstall('exit 3')
    const brokenBoot = await boot(broken.root)

    assert.deepEqual(brokenBoot.prompts, ['bootstrap-needed'], 'a launcher that fails is still unusable')
    assert.equal(broken.runs(), 1, 'a definitive failure is not retried')
  },
  30_000
)

// The updater asks the same resolver whether the pair is runnable; there an
// unproven runtime must keep meaning --repair, not --update.
test.skipIf(process.platform === 'win32')(
  'the strict default still treats a timed-out probe as unusable for the updater',
  async () => {
    const resolve = await loadResolver()
    const backend = await resolve(makeInstall('sleep 30').root, [])

    assert.equal(backend, null)
    assert.deepEqual(chooseUpdaterArgs({ runtimeUsable: backend !== null }, 'main'), ['--repair', '--branch', 'main'])
  },
  30_000
)
