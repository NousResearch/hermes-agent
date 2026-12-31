// @vitest-environment jsdom
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { $pluginRecords, setPluginEnabled } from './plugins-store'
import { refreshPluginPages } from './refresh-plugin-pages'
import { discoverRuntimePlugins, watchRuntimePlugins } from './runtime-loader'
import { routeBlobImportsToDataUrls } from './runtime-loader.test-helpers'

const root = '/local/.hermes/desktop-plugins'
const loads: string[] = []
const reconcile = vi.fn<() => Promise<string[]>>()
let fileChanged: (change: { id: string }) => void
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
    onPreviewFileChanged: (listener: typeof fileChanged) => (fileChanged = listener),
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
    watchDirectory: async () => ({ id: 'root' }),
    watchPreviewFile: async (file: string) => ({ id: file })
  }
  watchRuntimePlugins()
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

it('waits for a draft wherever it is, also when another window already made the copy', async () => {
  vi.useFakeTimers({ toFake: ['setTimeout'] })
  // A plugin's dialog: drawn outside its page, and the person has clicked elsewhere since.
  document.body.innerHTML = '<div role="dialog"><textarea></textarea></div>'
  const field = document.querySelector('textarea')!
  field.value = 'half a sentence'
  field.dispatchEvent(new Event('input', { bubbles: true }))
  disk.board = copy('board', 2)
  reconcile.mockReset()
  reconcile.mockResolvedValue([])
  fileChanged({ id: `${root}/board/plugin.js` })
  const done = refreshPluginPages()
  await vi.advanceTimersByTimeAsync(60_000)
  expect(reconcile).not.toHaveBeenCalled()
  expect(loads).toEqual([])

  field.value = ''
  await vi.advanceTimersByTimeAsync(2_000)
  await done
  expect(loads).toEqual(['board 2'])
})

it('notices that another window turned a folder without a package into one', async () => {
  disk.plain = { 'plugin.js': copy('plain', 1)['plugin.js'] }
  await discoverRuntimePlugins()
  await setPluginEnabled('plain', true)
  loads.length = 0
  disk.plain = copy('plain', 2)
  reconcile.mockResolvedValue([])
  await refreshPluginPages()
  await refreshPluginPages()
  expect(loads).toEqual(['plain 2'])
})

it('keeps a draft begun while the new page was being read', async () => {
  vi.useFakeTimers({ toFake: ['setTimeout'] })
  document.body.innerHTML = '<textarea></textarea>'
  const field = document.querySelector('textarea')!
  reconcile.mockReset()
  reconcile.mockImplementation(async () => {
    disk.board = copy('board', 2)
    field.value = 'just begun'
    field.dispatchEvent(new Event('input', { bubbles: true }))

    return [`${root}/board`]
  })
  const done = refreshPluginPages()
  await vi.advanceTimersByTimeAsync(60_000)
  expect(reconcile).toHaveBeenCalledOnce()
  expect(loads).toEqual([])

  field.value = ''
  await vi.advanceTimersByTimeAsync(2_000)
  await done
  expect(loads).toEqual(['board 2'])
})

it('does not wait for text nobody typed, a search left standing or the address in the browser', async () => {
  document.body.innerHTML =
    '<div data-plugin-page><textarea>saved settings</textarea></div><div data-slot="search-field"><input type="text"></div><div data-slot="preview-browser-bar"><input type="text"></div>'

  for (const field of document.querySelectorAll('input')) {
    field.value = 'example.com'
    field.dispatchEvent(new Event('input', { bubbles: true }))
  }

  disk.board = copy('board', 2)
  reconcile.mockResolvedValue([])
  await refreshPluginPages()
  expect(loads).toEqual(['board 2'])
})
