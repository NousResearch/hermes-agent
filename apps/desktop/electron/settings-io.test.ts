import assert from 'node:assert/strict'
import { promises as fs } from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import { test } from 'vitest'

import { createSettingsQueue, replaceAtomically } from './settings-io'

test('a slow settings save orders subsequent reads and patches but leaves other files free', async () => {
  const dir = await fs.mkdtemp(path.join(os.tmpdir(), 'hermes-settings-'))
  const file = path.join(dir, 'settings.json')
  const queue = createSettingsQueue()
  let release!: () => void
  const blocked = new Promise<void>(resolve => {
    release = resolve
  })

  try {
    const first = queue.run(file, async () => {
      await blocked
      await replaceAtomically(file, '{"enabled":true}')
    })
    const second = queue.run(file, async () => {
      const saved = JSON.parse(await fs.readFile(file, 'utf8'))
      await replaceAtomically(file, JSON.stringify({ ...saved, key: 'F8' }))
    })
    const read = queue.run(file, () => fs.readFile(file, 'utf8'))
    const drained = queue.drain()

    assert.equal(await queue.run('other', async () => 'ready'), 'ready')
    assert.equal(queue.hasPending(), true)
    release()
    await drained
    assert.equal(queue.hasPending(), false)
    await Promise.all([first, second])
    assert.deepEqual(JSON.parse(await read), { enabled: true, key: 'F8' })
    assert.deepEqual(await fs.readdir(dir), ['settings.json'])
  } finally {
    release()
    await fs.rm(dir, { recursive: true, force: true })
  }
})

test('failed saves reject their own callers without losing the next setting', async () => {
  const queue = createSettingsQueue()
  const failed = queue.run('file', async () => {
    throw new Error('disk full')
  })
  const retry = queue.run('file', async () => 'saved')
  await assert.rejects(failed, /disk full/)
  assert.equal(await retry, 'saved')
  assert.equal(queue.hasPending(), false)
})
