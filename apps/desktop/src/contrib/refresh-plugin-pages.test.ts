// @vitest-environment jsdom
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { $pluginRecords, setPluginEnabled } from './plugins-store'
import { refreshPluginPages } from './refresh-plugin-pages'
import { discoverRuntimePlugins } from './runtime-loader'
import { routeBlobImportsToDataUrls } from './runtime-loader.test-helpers'

const root = '/local/.hermes/desktop-plugins'
const loads: string[] = []
const reconcile = vi.fn<() => Promise<string[]>>()
let disk: Record<string, Record<string, string>>
let restore: () => void

const copy = (name: string, version: number) => ({
  '.hermes-package.json': JSON.stringify({ package: name, source: `/p/${name}`, version: String(version) }),
  'plugin.js': `export default { id: '${name}', register() { globalThis.__loads.push('${name} ${version}') } }`
})

beforeEach(async () => {
  disk = { board: copy('board', 1), other: copy('other', 1) }
  loads.length = 0
  vi.stubGlobal('__loads', loads)
  restore = routeBlobImportsToDataUrls()
  $pluginRecords.set({})
  ;(window as unknown as { hermesDesktop: unknown }).hermesDesktop = {
    desktopPluginsRoot: async () => root,
    onPreviewFileChanged: vi.fn(),
    readDir: async (dir: string) => ({
      entries: (dir === root ? Object.keys(disk) : Object.keys(disk[dir.split('/').at(-1)!] ?? {})).map(name => ({
        isDirectory: dir === root,
        name,
        path: `${dir}/${name}`
      }))
    }),
    readFileText: async (file: string) => ({ text: disk[file.split('/').at(-2)!][file.split('/').at(-1)!] }),
    reconcileDesktopPlugins: reconcile,
    stopPreviewFileWatch: async () => true,
    watchPreviewFile: async () => ({ id: 'w' })
  }
  await discoverRuntimePlugins()
  await setPluginEnabled('board', true)
  await setPluginEnabled('other', true)
  loads.length = 0
})

afterEach(() => {
  restore()
  vi.useRealTimers()
  document.body.innerHTML = ''
  delete (window as unknown as { hermesDesktop?: unknown }).hermesDesktop
})

it('takes over the updated page only, also when another window made the copy', async () => {
  reconcile.mockImplementationOnce(async () => {
    disk.board = copy('board', 2)

    return [`${root}/board`]
  })
  await refreshPluginPages()
  expect(loads).toEqual(['board 2'])

  // The other window was first, so there is nothing left for this one to copy.
  disk.board = copy('board', 3)
  reconcile.mockResolvedValue([])
  await refreshPluginPages()
  await refreshPluginPages()
  expect(loads).toEqual(['board 2', 'board 3'])
})

it('waits while somebody has text in a plugin page', async () => {
  vi.useFakeTimers({ toFake: ['setTimeout'] })
  document.body.innerHTML = '<div data-plugin-page><textarea>half a sentence</textarea></div>'
  disk.board = copy('board', 2)
  reconcile.mockClear()
  reconcile.mockResolvedValue([])
  const done = refreshPluginPages()
  await vi.advanceTimersByTimeAsync(60_000)
  expect(reconcile).not.toHaveBeenCalled()

  document.querySelector('textarea')!.value = ''
  await vi.advanceTimersByTimeAsync(2_000)
  await done
  expect(loads).toEqual(['board 2'])
})
