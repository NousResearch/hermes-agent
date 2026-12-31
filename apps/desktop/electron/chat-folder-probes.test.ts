import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import { afterEach, beforeEach, expect, test, vi } from 'vitest'

import { gitRootForIpc } from './git-root'
import { resolvePreviewFilePath } from './hardening'
import { previewFileMetadata } from './preview-file-metadata'

// A chat's folder can sit on a sleeping drive or a share that stopped answering. A blocking file
// call there stops every window of the app until the drive answers, so none may name the folder.
let folder: string
let blocking: string[]

beforeEach(() => {
  folder = fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-chat-folder-'))
  fs.mkdirSync(path.join(folder, 'a', 'b'), { recursive: true })
  fs.writeFileSync(path.join(folder, 'a', 'b', 'notes.md'), '# notes\n')
  blocking = []

  for (const name of ['accessSync', 'existsSync', 'lstatSync', 'openSync', 'readFileSync', 'statSync'] as const) {
    const real = fs[name] as (...args: unknown[]) => unknown

    vi.spyOn(fs, name).mockImplementation(((...args: unknown[]) => {
      if (String(args[0]).startsWith(folder)) {
        blocking.push(name)
      }

      return real(...args)
    }) as never)
  }
})

afterEach(() => {
  vi.restoreAllMocks()
  fs.rmSync(folder, { recursive: true, force: true })
})

test("opening the Files panel or a file link makes no blocking call on the chat's folder", async () => {
  const file = path.join(folder, 'a', 'b', 'notes.md')

  expect(await gitRootForIpc(path.dirname(file))).toBeNull()
  expect(await resolvePreviewFilePath('notes.md:3', 'notes.md:3', path.dirname(file), folder, folder, true)).toBe(file)
  expect(await previewFileMetadata(file, 'text/markdown', false)).toEqual({ binary: false, byteSize: 8, large: false })
  expect(blocking).toEqual([])
})
