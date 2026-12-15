import { execFile } from 'node:child_process'
import { fileURLToPath } from 'node:url'
import { promisify } from 'node:util'
import { expect, test } from 'vitest'

// The nested suite cold-starts one node and spawns ~8 more for its helper CLI legs. That is ~1 s on an
// idle box, but this lane runs every vitest worker at once, so its wall time is load-dependent. The
// child's own timeout is the bound this wrapper means; the test budget covers it so vitest's 5 s
// default never decides, and the async spawn keeps the worker free to enforce both.
const CHILD_TIMEOUT_MS = 30_000

test('Windows packaged-update helper contracts run in the ordinary JS lane', async () => {
  const suite = fileURLToPath(new URL('../tests/install/e2e-assets/windows-bundled-helpers.test.mjs', import.meta.url))
  const { stdout } = await promisify(execFile)(process.execPath, ['--test', suite], { encoding: 'utf8', timeout: CHILD_TIMEOUT_MS })
  expect(stdout).toMatch(/(?:fail 0|# fail 0)/)
}, CHILD_TIMEOUT_MS + 10_000)
