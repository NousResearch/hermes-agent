import { spawnSync } from 'node:child_process'
import { createRequire } from 'node:module'

import { expect, test } from 'vitest'

const require = createRequire(import.meta.url)
const lefthook = require.resolve('lefthook')
const root = new URL('../', import.meta.url)

test('pre-commit lints mixed TUI and Hermes Ink changes from each workspace root', () => {
  const result = spawnSync(
    process.execPath,
    [
      lefthook,
      'run',
      'pre-commit',
      '--no-auto-install',
      '--no-stage-fixed',
      '--skip-lfs',
      '--no-tty',
      '--colors',
      'off',
      '--file',
      'ui-tui/src/app/slash/types.ts',
      '--file',
      'ui-tui/packages/hermes-ink/src/entry-exports.ts'
    ],
    { cwd: root, encoding: 'utf8', env: { ...process.env, LEFTHOOK: '1' }, timeout: 45_000 }
  )
  const output = `${result.stdout}\n${result.stderr}`
  expect(result.error).toBeUndefined()
  expect(result.status, output).toBe(0)
  expect(output).toMatch(/^✓ lint tui \(/m)
  expect(output).toMatch(/^✓ lint hermes-ink \(/m)
}, 60_000)
