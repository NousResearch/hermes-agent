import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import { afterEach, beforeEach, expect, test, vi } from 'vitest'

import { isLaunchableLocalPath } from './local-filesystem-path'
import { previewFileMetadata } from './preview-metadata'

// Paths from chats and sessions: a share that is gone answers after 21 s, and a synchronous
// question would hold every window for that long.
const SYNC = Object.entries(fs).flatMap(([name, value]) =>
  name.endsWith('Sync') && typeof value === 'function' ? [name] : []
)
let dir = ''
let spies: ReturnType<typeof vi.spyOn>[] = []

beforeEach(() => {
  dir = fs.realpathSync.native(fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-silent-')))
  fs.writeFileSync(path.join(dir, 'notes.txt'), 'hello')
  fs.writeFileSync(path.join(dir, 'data.bin'), Buffer.from([0, 1, 2]))
  spies = SYNC.map(name => vi.spyOn(fs, name as 'statSync'))
})

afterEach(() => {
  spies.forEach(spy => spy.mockRestore())
  fs.rmSync(dir, { force: true, recursive: true })
})

const asked = () => SYNC.filter((_name, index) => spies[index].mock.calls.length > 0)

test('the preview of an existing file reads its facts off the main thread', async () => {
  const facts = await previewFileMetadata(path.join(dir, 'notes.txt'), 'text/plain', false, 4)
  expect(facts).toEqual({ binary: false, byteSize: 5, large: true })
  expect(await previewFileMetadata(path.join(dir, 'data.bin'), 'text/plain', false, 4)).toMatchObject({
    binary: true
  })
  // An automatic card shows the size only and does not open the file.
  expect(await previewFileMetadata(path.join(dir, 'data.bin'), 'text/plain', true, 4)).toMatchObject({
    binary: false
  })
  expect(await previewFileMetadata(path.join(dir, 'gone'), 'text/plain', false, 4)).toEqual({
    binary: false,
    byteSize: 0,
    large: false
  })
  expect(asked()).toEqual([])
})

test('whether a click would run a program is judged off the main thread', async () => {
  expect(await isLaunchableLocalPath(path.join(dir, 'notes.txt'))).toBe(false)
  expect(await isLaunchableLocalPath(path.join(dir, 'setup.exe'))).toBe(true)
  expect(asked()).toEqual([])
})

// Windows cannot name the target on some virtual drives, where Node's own walk still can.
test('a link to a program is judged by the program, also where the system cannot resolve it', async () => {
  const link = path.join(dir, 'notes.pdf')
  fs.mkdirSync(path.join(dir, 'Tool.app'))
  // A junction needs no rights on Windows; elsewhere this is an ordinary link.
  fs.symlinkSync(path.join(dir, 'Tool.app'), link, 'junction')
  const native = vi.spyOn(fs.promises, 'realpath').mockRejectedValue(new Error('EISDIR'))

  try {
    expect(await isLaunchableLocalPath(link, 'darwin')).toBe(true)
  } finally {
    native.mockRestore()
  }
})
