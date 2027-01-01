import { mkdtempSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

import { afterAll } from 'vitest'

// The composer, history, logs and exports save under HERMES_HOME, or ~/.hermes without it. Each test file gets
// an empty user home, so none can reach the developer's. Plain assignments: `vi.unstubAllEnvs()` returns to
// these values, and child processes inherit them.
const home = mkdtempSync(join(tmpdir(), 'ink-test-home-'))

process.env.HOME = home
process.env.USERPROFILE = home // what os.homedir() reads on Windows
process.env.HERMES_HOME = join(home, '.hermes')

afterAll(() => rmSync(home, { force: true, maxRetries: 3, recursive: true }))
