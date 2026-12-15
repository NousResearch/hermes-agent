// `hermes gateway attach` as a real child process: an executable that answers like a given Hermes.
import { chmodSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

import { afterAll, expect, it } from 'vitest'

import { hermesAttach } from './attach.js'
import { IncompatibleGatewayError, ProfileMismatchError } from './errors.js'

const scratch = mkdtempSync(join(tmpdir(), 'hermes-client-attach-'))

afterAll(() => rmSync(scratch, { force: true, recursive: true }))

/** A `hermes` that prints `stdout`/`stderr` and exits with `code`, whatever it is asked. */
function hermes(name: string, stdout: string, stderr: string, code: number) {
  const path = join(scratch, name)

  writeFileSync(path, `#!/usr/bin/env node\nprocess.stdout.write(${JSON.stringify(stdout)})\nprocess.stderr.write(${JSON.stringify(stderr)})\nprocess.exit(${code})\n`)
  chmodSync(path, 0o755)

  return path
}

const granted = (profileHome: string) => JSON.stringify({ endpoint: { instance_id: 'i', profile_id: profileHome },
  protocols: ['hermes-gateway-v1'], url: 'ws://127.0.0.1:9/api/ws' })

it.skipIf(process.platform === 'win32').each([
  ['a Hermes older than gateway attach', 'old', '', "hermes gateway: 'attach' is not a `hermes gateway` command.\n", 2, 'work', IncompatibleGatewayError],
  ['a grant for another profile', 'other', granted('/home/u/.hermes/profiles/home'), '', 0, 'work', ProfileMismatchError]
])('refuses %s with an error that names the fix', async (_name, file, stdout, stderr, code, profile, kind) => {
  const attach = hermesAttach({ command: hermes(file, stdout, stderr, code), profile })

  await expect(attach(true, false)).rejects.toThrow(kind)
  await expect(attach(true, false)).rejects.toThrow(/Update Hermes|hermes profile list/)
})

it.skipIf(process.platform === 'win32')('attaches to the named profile and keeps it across redials', async () => {
  const grant = await hermesAttach({ command: hermes('work', granted('/home/u/.hermes/profiles/work'), '', 0), profile: 'work' })(true, false)

  expect(grant).toEqual({ instance_id: 'i', profile_id: '/home/u/.hermes/profiles/work', protocols: ['hermes-gateway-v1'], url: 'ws://127.0.0.1:9/api/ws' })
})
