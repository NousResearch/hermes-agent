import { execFileSync } from 'node:child_process'
import { homedir } from 'node:os'
import { basename, join } from 'node:path'

import { expect, it, vi } from 'vitest'

// vitest.setup.ts: a test that sets no home must never write into the developer's.
it('gives tests and their child processes a temporary home, also after stubs are undone', () => {
  vi.stubEnv('HERMES_HOME', undefined)
  vi.stubEnv('HOME', '/elsewhere')
  vi.unstubAllEnvs()

  expect(basename(homedir())).toMatch(/^ink-test-home-/)
  expect(process.env.HERMES_HOME).toBe(join(homedir(), '.hermes'))

  const child = 'console.log(JSON.stringify([require("os").homedir(), process.env.HERMES_HOME]))'

  expect(JSON.parse(execFileSync(process.execPath, ['-e', child], { encoding: 'utf8' }))).toEqual([
    homedir(),
    join(homedir(), '.hermes')
  ])
})
