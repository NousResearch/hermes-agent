import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import type { OpenDialogOptions } from 'electron'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { selectPaths, selectPathsDialogProperties } from './select-paths-dialog'

describe('selectPathsDialogProperties', () => {
  it('lets a directory picker create a new folder (macOS hides New Folder without createDirectory)', () => {
    const properties = selectPathsDialogProperties({ directories: true, multiple: false })

    expect(properties).toContain('openDirectory')
    expect(properties).toContain('createDirectory')
  })

  it('keeps file pickers file-only and multi-select by default', () => {
    const properties = selectPathsDialogProperties({})

    expect(properties).toContain('openFile')
    expect(properties).toContain('multiSelections')
    expect(properties).not.toContain('openDirectory')
    expect(properties).not.toContain('createDirectory')
  })

  it('drops multi-select only when the caller opts out', () => {
    expect(selectPathsDialogProperties({ directories: true })).toContain('multiSelections')
    expect(selectPathsDialogProperties({ directories: true, multiple: false })).not.toContain('multiSelections')
  })
})

describe('selectPaths', () => {
  let root: string
  let shots: string
  let statePath: string

  beforeEach(() => {
    root = fs.mkdtempSync(path.join(os.tmpdir(), 'select-paths-'))
    shots = path.join(root, 'shots')
    statePath = path.join(root, 'picker-state.json')
    fs.mkdirSync(shots)
  })

  afterEach(() => fs.rmSync(root, { recursive: true, force: true }))

  /** Picks `filePaths` (none = cancel) in a dialog that defaults to /chat; resolves to where it opened. */
  async function openedAt(rememberAs?: string, ...filePaths: string[]) {
    const showOpenDialog = vi.fn(async (_options: OpenDialogOptions) => ({ canceled: !filePaths.length, filePaths }))

    expect(await selectPaths({ defaultPath: '/chat', rememberAs }, { showOpenDialog, statePath })).toEqual(filePaths)

    return showOpenDialog.mock.calls[0][0].defaultPath
  }

  it('reopens a named picker in the folder it was last picked from, ahead of the default path', async () => {
    expect(await openedAt('attach-file', path.join(shots, 'a.png'))).toBe('/chat')
    expect(await openedAt('attach-file')).toBe(shots)
    // A cancel forgets nothing, and other pickers are unaffected.
    expect(await openedAt('attach-file')).toBe(shots)
    expect(await openedAt('attach-image')).toBe('/chat')
    expect(await openedAt()).toBe('/chat')
  })

  it('falls back to the default path, and still returns the pick, when the memory is unusable', async () => {
    await openedAt('attach-file', path.join(shots, 'a.png'))
    fs.rmSync(shots, { recursive: true })
    expect(await openedAt('attach-file')).toBe('/chat')

    fs.writeFileSync(statePath, '{"attach-file":')
    expect(await openedAt('attach-file')).toBe('/chat')

    statePath = path.join(root, 'missing', 'picker-state.json')
    expect(await openedAt('attach-file', path.join(root, 'b.png'))).toBe('/chat')
  })
})
