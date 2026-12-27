import fs from 'node:fs/promises'
import os from 'node:os'
import path from 'node:path'

import { expect, test } from 'vitest'

import { runGatewayEnsure, runGatewayOwnerRestart } from './local-gateway'

// A real bounded client against a fake `hermes`: `new` knows `--when-idle` and `--detach`;
// `detach` accepts `--when-idle` but predates `--detach`; `legacy` predates both and rejects
// them the way argparse does. Each run appends its argv, so the test reads what was executed.
async function fakeHermes(kind: 'new' | 'detach' | 'when-idle' | 'legacy') {
  const dir = await fs.mkdtemp(path.join(os.tmpdir(), 'gw-detach-'))
  const calls = path.join(dir, 'calls')

  const reject = kind === 'detach'
    ? 'case " $* " in *" --detach "*) echo "hermes: error: unrecognized arguments: --detach" >&2; exit 2;; esac\n'
    : kind === 'when-idle'
      ? 'case " $* " in *" --when-idle "*) echo "hermes: error: unrecognized arguments: --when-idle" >&2; exit 2;; esac\n'
      : kind === 'legacy'
      ? 'unknown=""\ncase " $* " in *" --when-idle "*) unknown="$unknown --when-idle";; esac\ncase " $* " in *" --detach "*) unknown="$unknown --detach";; esac\nif [ -n "$unknown" ]; then echo "hermes: error: unrecognized arguments:$unknown" >&2; exit 2; fi\n'
      : ''

  const bin = path.join(dir, 'hermes')
  await fs.writeFile(bin, `#!/bin/sh\necho "$*" >> "${calls}"\n${reject}echo "✓ restarted"\n`, { mode: 0o755 })
  const run = (args: string[]) => runGatewayEnsure({ command: bin, args, env: {}, shell: false }, dir, dir, {}, { timeoutMs: 5000, label: 'hermes gateway restart' })

  return { run, calls: async () => (await fs.readFile(calls, 'utf8')).trim().split('\n') }
}

test.skipIf(process.platform === 'win32')('a healthy stale-owner restart asks for an idle detached replacement', async () => {
  const hermes = await fakeHermes('new')
  const result = await runGatewayOwnerRestart(hermes.run, 'work')

  expect(result.code).toBe(0)
  expect(await hermes.calls()).toEqual(['--profile work gateway restart --when-idle --detach'])
})

// apps/desktop/AGENTS.md "Compatibility": a runtime older than `--detach` still restarts (its old
// behaviour, which works under a service) instead of failing on the flag and leaving the stale owner.
test.skipIf(process.platform === 'win32')('a runtime that accepts --detach but rejects --when-idle still restarts the owner', async () => {
  const hermes = await fakeHermes('when-idle')
  const result = await runGatewayOwnerRestart(hermes.run, 'default')

  expect(result.code).toBe(0)
  expect(await hermes.calls()).toEqual([
    '--profile default gateway restart --when-idle --detach',
    '--profile default gateway restart --detach'
  ])
})

test.skipIf(process.platform === 'win32')('a runtime that predates --detach still restarts the owner', async () => {
  const hermes = await fakeHermes('detach')
  const result = await runGatewayOwnerRestart(hermes.run, 'default')

  expect(result.code).toBe(0)
  expect(await hermes.calls()).toEqual(['--profile default gateway restart --when-idle --detach', '--profile default gateway restart --when-idle'])
})

// A runtime older than `--when-idle` and `--detach` rejects the pair; retrying with either
// flag still present fails again and used to become a boot failure.
test.skipIf(process.platform === 'win32')('a runtime that predates --when-idle and --detach still restarts the owner', async () => {
  const hermes = await fakeHermes('legacy')
  const result = await runGatewayOwnerRestart(hermes.run, 'default')

  expect(result.code).toBe(0)
  expect(await hermes.calls()).toEqual([
    '--profile default gateway restart --when-idle --detach',
    '--profile default gateway restart'
  ])
})
