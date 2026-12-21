import assert from 'node:assert/strict'
import { promises as fs } from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import { test } from 'vitest'

import { createSyncReceiptReader } from './sync-receipt'

test('overlapping receipt requests share a read and the next one sees updates, including recovery', async () => {
  const home = await fs.mkdtemp(path.join(os.tmpdir(), 'hermes-receipt-'))
  const file = path.join(home, 'logs', 'update_receipts', 'latest.json')
  const read = createSyncReceiptReader(home)

  try {
    assert.equal(await read(), null)
    await fs.mkdir(path.dirname(file), { recursive: true })
    await fs.writeFile(file, '\uFEFF{"outcome":"ok"}')
    const first = read()
    assert.equal(read(), first)
    assert.deepEqual(await first, { outcome: 'ok' })
    await fs.writeFile(file, '{')
    assert.equal(await read(), null)
    await fs.writeFile(file, '{"outcome":"failed"}')
    assert.deepEqual(await read(), { outcome: 'failed' })
  } finally {
    await fs.rm(home, { recursive: true, force: true })
  }
})
