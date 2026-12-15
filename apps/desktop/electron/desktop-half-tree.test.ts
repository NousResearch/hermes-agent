import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import { afterEach, expect, it, vi } from 'vitest'

import { copyHolds } from './desktop-half-tree'

const roots: string[] = []

function tree(content: Buffer) {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-desktop-half-'))
  roots.push(root)
  fs.writeFileSync(path.join(root, 'plugin.js'), content)

  return root
}

afterEach(() => {
  vi.restoreAllMocks()

  for (const root of roots.splice(0)) {
    fs.rmSync(root, { recursive: true, force: true })
  }
})

it('compares the last byte after a full chunk even when the sizes match', async () => {
  const bytes = Buffer.alloc(1024 * 1024 + 1, 42)
  const source = tree(bytes)
  const target = tree(bytes)

  expect(await copyHolds(source, target, new Set(), true)).toBe(true)

  bytes[bytes.length - 1] = 43
  fs.writeFileSync(path.join(target, 'plugin.js'), bytes)

  expect(await copyHolds(source, target, new Set(), true)).toBe(false)
})

it('checks real EOF even if both files were empty at listing time', async () => {
  const source = tree(Buffer.alloc(0))
  const target = tree(Buffer.alloc(0))

  expect(await copyHolds(source, target, new Set(), true)).toBe(true)

  const open = fs.promises.open

  vi.spyOn(fs.promises, 'open').mockImplementationOnce(async (...args) => {
    // A package changed between the listing and the byte comparison.
    fs.appendFileSync(path.join(source, 'plugin.js'), 'changed')

    return open(...args)
  })

  expect(await copyHolds(source, target, new Set(), true)).toBe(false)
})
