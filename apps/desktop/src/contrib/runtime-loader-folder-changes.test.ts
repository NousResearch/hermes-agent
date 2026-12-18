// @vitest-environment jsdom
import { mkdirSync, mkdtempSync, readFileSync, renameSync, rmSync, symlinkSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import type { HermesReadDirResult } from '@/global'

import { $pluginDecisions, $pluginRecords } from './plugins-store'
import { discoverRuntimePlugins } from './runtime-loader'
import { routeBlobImportsToDataUrls } from './runtime-loader.test-helpers'

let root: string
let folder: string
let restore: () => void
const evaluated = vi.fn()
// Exercise the real directory bridge without pulling Electron into the renderer tsconfig.
const { readDirForIpc } = await vi.importActual<{ readDirForIpc: (path: string) => Promise<HermesReadDirResult> }>(
  '../../electron/fs-read-dir'
)
const list = vi.fn(readDirForIpc)
const read = vi.fn(async (path: string) => ({ text: readFileSync(path, 'utf8') }))
const marker = '.hermes-package.json'
const mark = () => writeFileSync(join(folder, marker), JSON.stringify({ package: 'orchard' }))
const source = (revision: string) =>
  `globalThis.__orchard(${JSON.stringify(revision)}); export default { id: 'orchard', register() {} }`

beforeEach(() => {
  root = mkdtempSync(join(tmpdir(), 'orchard-'))
  folder = join(root, 'plugins', 'orchard')
  mkdirSync(folder, { recursive: true })
  evaluated.mockClear()
  list.mockReset()
  read.mockReset()
  vi.stubGlobal('__orchard', evaluated)
  vi.stubGlobal('hermesDesktop', {
    desktopPluginsRoot: async () => join(root, 'plugins'),
    readDir: list,
    readFileText: read
  })
  restore = routeBlobImportsToDataUrls()
})

afterEach(async () => {
  list.mockResolvedValue({ entries: [] })
  await discoverRuntimePlugins()
  restore()
  vi.unstubAllGlobals()
  rmSync(root, { force: true, recursive: true })
})

it('defers a reload when a package marker appears while the folder listing is in flight', async () => {
  writeFileSync(join(folder, 'plugin.js'), source('racing'))
  let published = false
  list.mockImplementation(async path => {
    const result = await readDirForIpc(path)
    if (!published && path === folder && read.mock.calls.some(([file]) => file === join(folder, 'plugin.js'))) {
      mark()
      published = true
    }
    return result
  })
  await discoverRuntimePlugins()
  expect(published).toBe(true)
  expect(evaluated).not.toHaveBeenCalled()
  expect($pluginRecords.get().orchard.status).toBe('disabled')
})

it('does not evaluate a plugin beside an interrupted marker write', async () => {
  writeFileSync(join(folder, 'plugin.js'), source('partial'))
  writeFileSync(join(folder, marker), '{"package":"orch')
  await discoverRuntimePlugins()
  expect($pluginRecords.get().orchard.status).toBe('disabled')
  expect(evaluated).not.toHaveBeenCalled()
})

it('does not evaluate captured bytes across an in-place rename of an off package', async () => {
  mark()
  writeFileSync(join(folder, 'plugin.js'), source('rename'))
  const moved = join(root, 'plugins', 'moved')
  read.mockImplementationOnce(async path => {
    const text = readFileSync(path, 'utf8')
    renameSync(folder, moved)
    return { text }
  })
  await discoverRuntimePlugins()
  await discoverRuntimePlugins()
  expect($pluginRecords.get().moved.status).toBe('disabled')
  expect(evaluated).not.toHaveBeenCalled()
})

it('does not evaluate a symlink target replacing an off package folder', async () => {
  mark()
  writeFileSync(join(folder, 'plugin.js'), source('original'))
  await discoverRuntimePlugins()
  expect($pluginRecords.get().orchard.status).toBe('disabled')
  const target = join(root, 'replacement')
  mkdirSync(target)
  writeFileSync(join(target, 'plugin.js'), source('replacement'))
  renameSync(folder, join(root, 'old'))
  symlinkSync(target, folder, process.platform === 'win32' ? 'junction' : 'dir')
  await discoverRuntimePlugins()
  expect(evaluated).not.toHaveBeenCalled()
})

it('loads and reloads an explicitly enabled developer directory link until its folder is switched off', async () => {
  const checkout = join(root, 'checkout')
  renameSync(folder, checkout)
  symlinkSync(checkout, folder, process.platform === 'win32' ? 'junction' : 'dir')
  const file = join(checkout, 'plugin.js')
  const previous = $pluginDecisions.get()
  try {
    $pluginDecisions.set({ orchard: true, checkout: false })
    writeFileSync(file, source('dev-initial'))
    await discoverRuntimePlugins()
    expect($pluginRecords.get().orchard.status).toBe('loaded')
    writeFileSync(file, source('dev-edit'))
    await discoverRuntimePlugins()
    expect(evaluated.mock.calls).toEqual([['dev-initial'], ['dev-edit']])
    $pluginDecisions.set({ orchard: false, checkout: true })
    writeFileSync(file, source('dev-off'))
    await discoverRuntimePlugins()
    expect(evaluated).toHaveBeenCalledTimes(2)
  } finally {
    $pluginDecisions.set(previous)
  }
})

it.each(['package', 'link'])('discards bytes when an off %s becomes standalone during read', async kind => {
  $pluginDecisions.set({})
  if (kind === 'package') {
    mark()
  } else {
    const checkout = join(root, 'checkout')
    renameSync(folder, checkout)
    symlinkSync(checkout, folder, process.platform === 'win32' ? 'junction' : 'dir')
  }
  writeFileSync(join(folder, 'plugin.js'), source(kind))
  await discoverRuntimePlugins()
  expect(evaluated).not.toHaveBeenCalled()
  read.mockImplementationOnce(async path => {
    const text = readFileSync(path, 'utf8')
    renameSync(folder, join(root, 'aside'))
    mkdirSync(folder)
    writeFileSync(join(folder, 'plugin.js'), source(`new-${kind}`))
    return { text }
  })
  await discoverRuntimePlugins()
  await discoverRuntimePlugins()
  expect(evaluated.mock.calls).toEqual([[`new-${kind}`]])
})
