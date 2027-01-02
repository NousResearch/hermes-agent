import fs from 'node:fs/promises'
import os from 'node:os'
import path from 'node:path'

import { expect, test } from 'vitest'

import { runGatewayEnsure, runGatewayOwnerRestart } from './local-gateway'

// A real bounded client against a fake `hermes` that rejects the flags in `unknown` the way argparse
// does, all in one message. Each run appends its argv, so the test reads what was executed.
async function fakeHermes(unknown: string[]) {
  const dir = await fs.mkdtemp(path.join(os.tmpdir(), 'gw-detach-'))
  const calls = path.join(dir, 'calls')

  const reject =
    `bad=""\nfor a in "$@"; do case " ${unknown.join(' ')} " in *" $a "*) bad="$bad $a";; esac; done\n` +
    'if [ -n "$bad" ]; then echo "hermes: error: unrecognized arguments:$bad" >&2; exit 2; fi\n'

  const bin = path.join(dir, 'hermes')
  await fs.writeFile(bin, `#!/bin/sh\necho "$*" >> "${calls}"\n${reject}echo "✓ restarted"\n`, { mode: 0o755 })
  const run = (args: string[]) =>
    runGatewayEnsure(
      { command: bin, args, env: {}, shell: false },
      dir,
      dir,
      {},
      { timeoutMs: 5000, label: 'hermes gateway restart' }
    )

  return { run, calls: async () => (await fs.readFile(calls, 'utf8')).trim().split('\n') }
}

test.skipIf(process.platform === 'win32')(
  'a stale-owner restart lets live work finish and asks for a detached replacement',
  async () => {
    const hermes = await fakeHermes([])
    const result = await runGatewayOwnerRestart(hermes.run, 'work')

    expect(result.code).toBe(0)
    expect(await hermes.calls()).toEqual(['--profile work gateway restart --when-idle --detach'])
  }
)

// apps/desktop/AGENTS.md "Compatibility": a runtime older than a flag still restarts the way it knows
// instead of failing on the flag and leaving the stale owner.
test.skipIf(process.platform === 'win32').each([
  { unknown: ['--when-idle'], retry: '--profile default gateway restart --detach' },
  { unknown: ['--when-idle', '--detach'], retry: '--profile default gateway restart' }
])('a runtime that predates $unknown still restarts the owner', async ({ unknown, retry }) => {
  const hermes = await fakeHermes(unknown)
  const result = await runGatewayOwnerRestart(hermes.run, 'default')

  expect(result.code).toBe(0)
  expect(await hermes.calls()).toEqual(['--profile default gateway restart --when-idle --detach', retry])
})
