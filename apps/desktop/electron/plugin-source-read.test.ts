import fs from 'node:fs/promises'
import os from 'node:os'
import path from 'node:path'

import { afterEach, beforeEach, expect, it } from 'vitest'

import { readPluginSourceForIpc } from './plugin-source-read'

let dir: string

beforeEach(async () => {
  dir = await fs.mkdtemp(path.join(os.tmpdir(), 'hermes-plugin-source-'))
})

afterEach(async () => {
  await fs.rm(dir, { recursive: true, force: true })
})

it('returns a structured result for a missing plugin entry', async () => {
  const entry = path.join(dir, 'plugin.js')

  await expect(readPluginSourceForIpc(entry)).resolves.toMatchObject({
    ok: false,
    error: 'ENOENT',
    path: entry
  })
})

it('returns a size error without returning partial plugin source', async () => {
  const entry = path.join(dir, 'plugin.js')

  await fs.writeFile(entry, '')
  await fs.truncate(entry, 16 * 1024 * 1024 + 1)

  const result = await readPluginSourceForIpc(entry)

  expect(result).toMatchObject({ ok: false, error: 'EFBIG', path: entry })
  expect(result).not.toHaveProperty('text')
})

it('reads valid plugin source beyond the text preview limit in full', async () => {
  const entry = path.join(dir, 'plugin.js')
  const text = ' '.repeat(512 * 1024) + 'export default {}'

  await fs.writeFile(entry, text)

  await expect(readPluginSourceForIpc(entry)).resolves.toMatchObject({
    path: entry,
    text,
    truncated: false
  })
})

it('still rejects directories with the original error code', async () => {
  await expect(readPluginSourceForIpc(dir)).rejects.toMatchObject({ code: 'EISDIR' })
})
