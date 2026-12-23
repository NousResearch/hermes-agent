import { execFile } from 'node:child_process'
import { fileURLToPath } from 'node:url'
import { promisify } from 'node:util'
import { expect, test } from 'vitest'

// The nested suite spawns ~9 node and 3 Python children: ~1 s idle, several seconds while this lane
// runs every worker at once. Its own timeout is the bound; vitest's 5 s default must not decide first,
// and an async spawn keeps the worker free to report it.
const CHILD_TIMEOUT_MS = 30_000

test('Windows packaged-update helper contracts run in the ordinary JS lane', async () => {
  const suite = fileURLToPath(new URL('../tests/install/e2e-assets/windows-bundled-helpers.test.mjs', import.meta.url))
  const { stdout } = await promisify(execFile)(process.execPath, ['--test', suite], { encoding: 'utf8', timeout: CHILD_TIMEOUT_MS })
  expect(stdout).toMatch(/(?:fail 0|# fail 0)/)
}, CHILD_TIMEOUT_MS + 10_000)
