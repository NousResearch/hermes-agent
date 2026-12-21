import assert from 'node:assert/strict'
import { promises as fs } from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import { test } from 'vitest'

import { resolveVersionRoot } from './fs-probes'

test('About prefers a checkout, accepts worktrees and observes install changes on the next request', async () => {
  const dir = await fs.mkdtemp(path.join(os.tmpdir(), 'hermes-version-'))
  const source = path.join(dir, 'source')
  const active = path.join(dir, 'active')
  const override = path.join(dir, 'override')
  try {
    assert.equal(await resolveVersionRoot(undefined, source, active), active)
    for (const root of [source, active]) {
      await fs.mkdir(path.join(root, 'hermes_cli'), { recursive: true })
      await fs.writeFile(path.join(root, 'hermes_cli', 'main.py'), '')
    }
    assert.equal(await resolveVersionRoot(override, source, active), override)
    await fs.writeFile(path.join(active, '.git'), 'gitdir: elsewhere')
    assert.equal(await resolveVersionRoot(override, source, active), active)
    await fs.mkdir(path.join(source, '.git'))
    assert.equal(await resolveVersionRoot(undefined, source, active), source)
    assert.equal(await resolveVersionRoot(undefined, null, active), active)
  } finally {
    await fs.rm(dir, { recursive: true, force: true })
  }
})
