// @vitest-environment jsdom
import { QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, waitFor } from '@testing-library/react'
import { createElement } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { parseCatalog } from '@/app/capabilities/catalog/catalog-data'
import { $catalogCardView } from '@/app/capabilities/catalog/store'
import { PluginsTab } from '@/app/capabilities/plugins/plugins-tab'
import type { HermesReadDirResult } from '@/global'
import { queryClient } from '@/lib/query-client'
import { pluginDecisions } from '@/sdk/bridge'
import { grantPreviewScript, hasPreviewScriptGrant } from '@/store/plugin-preview-grants'
import { $gatewayState } from '@/store/session'
import { $shellChoice } from '@/store/shell-variant'

import {
  $pluginDecisions,
  $pluginRecords,
  enableCatalogDesktopPlugin,
  enablePackageDesktopHalf,
  publishPlugin,
  setPluginEnabled
} from './plugins-store'
import { discoverRuntimePlugins, uninstallDiskPlugin, watchRuntimePlugins } from './runtime-loader'
import { routeBlobImportsToDataUrls } from './runtime-loader.test-helpers'

// A disk plugin that is off never has its module imported: importing runs the module's top-level
// code, which has the whole renderer to itself whether or not register() is ever called.
const root = '/local/.hermes/desktop-plugins'
const readDir = vi.fn<(path: string) => Promise<HermesReadDirResult>>()
const readFileText = vi.fn<(path: string) => Promise<{ text: string }>>()

type Folders = Record<string, Record<string, string>>

function stubDisk(folders: Folders) {
  readDir.mockImplementation(async dir => {
    if (dir === root) {
      return { entries: Object.keys(folders).map(name => ({ isDirectory: true, name, path: `${root}/${name}` })) }
    }

    const files = folders[dir.slice(root.length + 1)] ?? {}

    return { entries: Object.keys(files).map(name => ({ isDirectory: false, name, path: `${dir}/${name}` })) }
  })
  readFileText.mockImplementation(async file => {
    const [folder, name] = file.slice(root.length + 1).split('/')

    return { text: folders[folder]?.[name] ?? '' }
  })
}

/** A plugin whose module body counts its evaluations in `globalThis.__evaluated[id]`. `rev` changes the
 *  source text, so each revision is a fresh module rather than a cached one. */
const countingPlugin = (id: string, rev = 0) =>
  `globalThis.__evaluated = globalThis.__evaluated ?? {}
globalThis.__evaluated[${JSON.stringify(id)}] = (globalThis.__evaluated[${JSON.stringify(id)}] ?? 0) + 1
export default { id: ${JSON.stringify(id)}, register() {} } // rev ${rev}`

const evaluated = (id: string) => {
  const counts = (globalThis as unknown as { __evaluated?: Record<string, number> }).__evaluated ?? {}

  return Object.hasOwn(counts, id) ? counts[id] : 0
}

const packageMarker = (name: string) => JSON.stringify({ package: name, source: `/x/plugins/${name}/desktop` })

let restore: () => void

beforeEach(() => {
  $pluginRecords.set({})
  $pluginDecisions.set({})
  readDir.mockReset()
  readFileText.mockReset()
  ;(window as unknown as { hermesDesktop: unknown }).hermesDesktop = {
    desktopPluginsRoot: vi.fn(async () => root),
    onPreviewFileChanged: vi.fn(),
    readDir,
    readFileText,
    stopPreviewFileWatch: vi.fn(async () => true),
    watchDirectory: vi.fn(async () => ({ id: 'd' })),
    watchPreviewFile: vi.fn(async () => ({ id: 'w' }))
  }
  restore = routeBlobImportsToDataUrls()
})

afterEach(() => {
  vi.unstubAllGlobals()
  restore()
  delete (window as unknown as { hermesDesktop?: unknown }).hermesDesktop
})

describe('disk plugins that are off', () => {
  it('a package half nobody turned on is listed but not imported until the user turns it on', async () => {
    stubDisk({ halfpkg: { '.hermes-package.json': packageMarker('halfpkg'), 'plugin.js': countingPlugin('halfpkg') } })

    await discoverRuntimePlugins()

    expect(evaluated('halfpkg')).toBe(0)
    expect($pluginRecords.get().halfpkg).toMatchObject({ kind: 'disk', packageName: 'halfpkg', status: 'disabled' })

    await setPluginEnabled('halfpkg', true)

    expect(evaluated('halfpkg')).toBe(1)
    expect($pluginRecords.get().halfpkg.status).toBe('loaded')
  })

  it('a plugin the user switched off is not imported again by a later reload', async () => {
    const files = { 'plugin.js': countingPlugin('solo') }
    stubDisk({ solo: files })
    await discoverRuntimePlugins()
    expect(evaluated('solo')).toBe(1)

    await setPluginEnabled('solo', false)
    files['plugin.js'] = countingPlugin('solo', 1)
    await discoverRuntimePlugins()

    expect(evaluated('solo')).toBe(1)
    expect($pluginRecords.get().solo.status).toBe('disabled')

    // Turning it back on loads the file as it is now.
    await setPluginEnabled('solo', true)

    expect(evaluated('solo')).toBe(2)
    expect($pluginRecords.get().solo.status).toBe('loaded')
  })

  it('loads a mismatched id and remembers its folder for the warning and switch', async () => {
    const files = { 'plugin.js': countingPlugin('renamed') }
    stubDisk({ 'renamed-folder': files })
    await discoverRuntimePlugins()
    expect($pluginRecords.get().renamed).toMatchObject({ folder: 'renamed-folder', status: 'loaded' })
    expect($pluginRecords.get()['renamed-folder']).toBeUndefined()

    await setPluginEnabled('renamed', false)
    expect($pluginDecisions.get()['renamed-folder']).toBe(false)
    expect($pluginDecisions.get().renamed).toBeUndefined()
    files['plugin.js'] = countingPlugin('renamed', 1)
    await discoverRuntimePlugins()
    expect(evaluated('renamed')).toBe(1)
    await setPluginEnabled('renamed', true)
    expect(evaluated('renamed')).toBe(2)
    expect($pluginRecords.get().renamed.status).toBe('loaded')
  })

  it('never imports an off mismatched package half, then replaces its folder row on enable', async () => {
    stubDisk({ pkg: { '.hermes-package.json': packageMarker('pkg'), 'plugin.js': countingPlugin('different') } })
    await discoverRuntimePlugins()
    expect(evaluated('different')).toBe(0)
    await enablePackageDesktopHalf('pkg')
    expect($pluginRecords.get().different).toMatchObject({ status: 'loaded', folder: 'pkg' })
    expect($pluginRecords.get().pkg).toBeUndefined()
  })

  it('the choice made on a folder holds whatever id its module exports', async () => {
    stubDisk({ 'held-folder': { 'plugin.js': countingPlugin('held') } })
    await setPluginEnabled('held-folder', false)

    await discoverRuntimePlugins()

    expect(evaluated('held')).toBe(0)
    expect($pluginRecords.get()['held-folder'].status).toBe('disabled')
  })

  it('a plugin switched off while its file is being read is not imported', async () => {
    const files = { 'plugin.js': countingPlugin('racer') }
    stubDisk({ racer: files })
    await discoverRuntimePlugins()
    expect(evaluated('racer')).toBe(1)

    let release!: () => void
    let reading!: () => void
    const held = new Promise<void>(resolve => (release = resolve))
    const reached = new Promise<void>(resolve => (reading = resolve))
    const read = readFileText.getMockImplementation()!
    readFileText.mockImplementation(async file => {
      if (file.endsWith('/plugin.js')) {
        reading()
        await held
      }

      return read(file)
    })
    files['plugin.js'] = countingPlugin('racer', 1)
    const reload = discoverRuntimePlugins()
    await reached
    await setPluginEnabled('racer', false)
    release()
    await reload

    expect(evaluated('racer')).toBe(1)
    expect($pluginRecords.get().racer.status).toBe('disabled')
  })

  it('keeps an opt-in package off when its listed marker cannot be read, even on enable', async () => {
    stubDisk({ fig: { '.hermes-package.json': packageMarker('fig'), 'plugin.js': countingPlugin('fig') } })
    await discoverRuntimePlugins()
    const read = readFileText.getMockImplementation()!
    readFileText.mockImplementation(async file => {
      if (file.endsWith('.hermes-package.json')) {
        throw new Error('temporarily unavailable')
      }

      return read(file)
    })
    await discoverRuntimePlugins()
    expect.soft(evaluated('fig')).toBe(0)
    await setPluginEnabled('fig', true)
    expect(evaluated('fig')).toBe(0)
    expect($pluginRecords.get().fig.status).toBe('disabled')
    readFileText.mockImplementation(read)
    await discoverRuntimePlugins()
    expect($pluginRecords.get().fig.status).toBe('loaded')
  })

  it('does not trust a partial folder listing even if it includes plugin.js', async () => {
    stubDisk({ guava: { 'plugin.js': countingPlugin('guava') } })
    const list = readDir.getMockImplementation()!
    let incomplete = true
    readDir.mockImplementation(async dir => {
      const listing = await list(dir)
      if (dir === `${root}/guava` && incomplete) {
        incomplete = false

        return { ...listing, error: 'partial listing' }
      }

      return listing
    })
    await discoverRuntimePlugins()
    expect(evaluated('guava')).toBe(0)
    await discoverRuntimePlugins()
    expect(evaluated('guava')).toBe(1)
  })

  it('never treats a malformed marker as a standalone install', async () => {
    stubDisk({ papaya: { '.hermes-package.json': '{}', 'plugin.js': countingPlugin('papaya') } })
    await discoverRuntimePlugins()
    expect(evaluated('papaya')).toBe(0)
  })

  it('file watch refreshes the install kind before importing a replacement package half', async () => {
    const files: Record<string, string> = { 'plugin.js': countingPlugin('changing') }
    stubDisk({ changing: files })
    const desktop = window.hermesDesktop!
    watchRuntimePlugins()
    await vi.waitFor(() => expect(desktop.watchPreviewFile).toHaveBeenCalledWith(`${root}/changing/plugin.js`))
    const before = $pluginRecords.get().changing
    files['.hermes-package.json'] = packageMarker('changing')
    files['plugin.js'] = countingPlugin('changed-half')
    const change = vi.mocked(desktop.onPreviewFileChanged).mock.calls[0][0]
    change({ id: 'w', path: `${root}/changing/plugin.js`, url: '' })
    await vi.waitFor(() => expect($pluginRecords.get().changing).not.toBe(before))
    expect(evaluated('changed-half')).toBe(0)
    expect($pluginRecords.get().changing).toMatchObject({ packageName: 'changing', status: 'disabled' })
  })

  it('does not evaluate a truncated dedicated source even when it still parses', async () => {
    stubDisk({ cut: { 'plugin.js': countingPlugin('cut') } })
    Object.assign(window.hermesDesktop!, {
      readPluginSource: async () => ({ text: countingPlugin('cut'), truncated: true })
    })
    await discoverRuntimePlugins()
    expect(evaluated('cut')).toBe(0)
  })

  it.each([
    ['malformed', '{', null, 0],
    ['empty', '', null, 0],
    ['empty legacy', null, '', 0],
    ['missing', null, null, 1]
  ] as const)('uses standalone defaults only for absent choices: %s', async (name, raw, legacy, expected) => {
    const keys = ['hermes.desktop.pluginDecisions.v2', 'hermes.desktop.disabledPlugins.v1']
    const previous = keys.map(key => localStorage.getItem(key))
    const write = (value: null | string, index: number) => {
      if (value === null) {
        localStorage.removeItem(keys[index])
      } else {
        localStorage.setItem(keys[index], value)
      }
    }
    ;[raw, legacy].forEach(write)
    vi.resetModules()
    try {
      stubDisk({ unknown: { 'plugin.js': countingPlugin(name) } })
      const fresh = await import('./runtime-loader')
      await fresh.discoverRuntimePlugins()
      expect(evaluated(name)).toBe(expected)
    } finally {
      previous.forEach(write)
      vi.resetModules()
    }
  })

  it.each([null, 'true', 1])('does not import for an unknown decision %s', async decision => {
    $pluginDecisions.set({ uncertain: decision as unknown as boolean })
    stubDisk({ uncertain: { 'plugin.js': countingPlugin('uncertain') } })
    await discoverRuntimePlugins()
    expect(evaluated('uncertain')).toBe(0)
  })

  it('gates dedicated source reads, including a catalog enable overtaken by a switch-off', async () => {
    const origin = JSON.stringify({ catalogName: 'berry', repo: 'fruit/berry' })
    stubDisk({ berry: { '.hermes-origin.json': origin, 'plugin.js': countingPlugin('berry') } })
    $pluginDecisions.set({ berry: false })
    const read = vi.fn(async () => ({ text: countingPlugin('berry', 1) }))
    Object.assign(window.hermesDesktop!, { readPluginSource: read })
    await discoverRuntimePlugins()
    expect(evaluated('berry')).toBe(0)
    read.mockImplementationOnce(async () => {
      await setPluginEnabled('berry', false)

      return { text: countingPlugin('berry', 2) }
    })
    await enableCatalogDesktopPlugin('berry')
    expect(evaluated('berry')).toBe(0)
    await enableCatalogDesktopPlugin('berry')
    expect(evaluated('berry')).toBe(1)
  })

  it('discards a superseded read even if the folder is back on', async () => {
    stubDisk({ slow: { 'plugin.js': countingPlugin('slow') } })
    $pluginDecisions.set({ slow: false })
    await discoverRuntimePlugins()
    expect(evaluated('slow')).toBe(0)
    readFileText.mockImplementationOnce(async () => {
      await setPluginEnabled('slow', false)
      await setPluginEnabled('slow', true)

      return { text: countingPlugin('stale') }
    })
    await setPluginEnabled('slow', true)
    expect(evaluated('stale')).toBe(0)
    expect(evaluated('slow')).toBe(1)
  })

  it('matches main for ON package, catalog, bundled shadow and standalone uninstall', async () => {
    const origin = { catalogName: 'store', repo: 'fruit/store', sha: '123' }
    $pluginDecisions.set({ half: true, shop: true, shipped: true })
    publishPlugin({ kind: 'bundled', id: 'shipped', name: 'Shipped', status: 'loaded' })
    stubDisk({
      half: { '.hermes-package.json': packageMarker('pair'), 'plugin.js': countingPlugin('half') },
      shop: { '.hermes-origin.json': JSON.stringify(origin), 'plugin.js': countingPlugin('shop') },
      shipped: { 'plugin.js': countingPlugin('shipped') }
    })
    await discoverRuntimePlugins()
    await enablePackageDesktopHalf('pair')
    await enableCatalogDesktopPlugin('store')
    expect($pluginRecords.get()).toMatchObject({
      half: { packageName: 'pair', status: 'loaded' },
      shop: { packageOrigin: origin, status: 'loaded' },
      shipped: { kind: 'bundled', status: 'loaded' },
      'shipped:disk-shadowed': { kind: 'disk', status: 'disabled' }
    })
    expect(['half', 'shop', 'shipped'].map(evaluated)).toEqual([1, 1, 1])
    const remove = vi.fn(async () => ({ ok: true }))
    expect(await uninstallDiskPlugin('shop', remove)).toEqual({ ok: true })
    expect(remove).toHaveBeenCalledWith({ name: 'shop' })
    expect($pluginRecords.get().shop).toBeUndefined()
    expect($pluginDecisions.get()).toEqual({ half: true, shop: true, shipped: true })
  })

  it.each([false, true])('Agent enable keeps a mismatched desktop half off (rescan: %s)', async rescan => {
    const files = { '.hermes-package.json': packageMarker('paired'), 'plugin.js': countingPlugin('differentId') }
    stubDisk({ paired: files })
    await discoverRuntimePlugins()
    await enablePackageDesktopHalf('paired')
    expect($pluginRecords.get().differentId.status).toBe('loaded')
    await setPluginEnabled('differentId', false)
    files['plugin.js'] = countingPlugin('differentId', 2)
    if (rescan) {
      await discoverRuntimePlugins()
    }
    const before = evaluated('differentId')
    await enablePackageDesktopHalf('paired', { keepUserChoice: true })
    expect($pluginDecisions.get().paired).toBe(false)
    expect($pluginRecords.get().differentId.status).toBe('disabled')
    expect(evaluated('differentId')).toBe(before)
  })

  it.each(['remove', 'replace', 'failed', 'disable'])('drops a late first import after %s', async action => {
    const register = vi.fn()
    const started = vi.fn()
    let release!: () => void
    vi.stubGlobal('recordVersion', register)
    vi.stubGlobal('started', started)
    vi.stubGlobal('waitForVersion', new Promise<void>(resolve => (release = resolve)))
    const files = {
      'plugin.js': `globalThis.started(); await globalThis.waitForVersion;
        ${action === 'failed' ? "throw new Error('old')" : ''}
        export default {id:'wave',register(){globalThis.recordVersion('A')}} // ${action}`
    }
    $pluginDecisions.set({ wave: false })
    stubDisk({ wave: files })
    await discoverRuntimePlugins()
    const pending = setPluginEnabled('wave', true)
    await vi.waitFor(() => expect(started).toHaveBeenCalled())
    if (action === 'remove') {
      await uninstallDiskPlugin('wave', async () => ({ ok: true }))
    } else if (action === 'disable') {
      await setPluginEnabled('wave', false)
    } else {
      files['plugin.js'] = `export default {id:'wave',register(){globalThis.recordVersion('B')}}`
      await discoverRuntimePlugins()
    }
    release()
    await pending
    const replaced = action === 'replace' || action === 'failed'
    expect(register.mock.calls).toEqual(replaced ? [['B']] : [])
    expect($pluginRecords.get().wave?.status).toBe(replaced ? 'loaded' : action === 'disable' ? 'disabled' : undefined)
  })

  it.each(['apricot-tool', 'aaa-tool'])('an inert package cannot reserve the id exported by %s', async folder => {
    stubDisk({
      apricot: { '.hermes-package.json': packageMarker('fruit'), 'plugin.js': countingPlugin('saffron') },
      [folder]: { 'plugin.js': countingPlugin('apricot') }
    })
    $pluginDecisions.set({ [folder]: true })
    await discoverRuntimePlugins()
    expect($pluginRecords.get().apricot).toMatchObject({ status: 'loaded', file: `${root}/${folder}/plugin.js` })
    expect(Object.values($pluginRecords.get())).toContainEqual(expect.objectContaining({ packageName: 'fruit' }))
    await enablePackageDesktopHalf('fruit')
    expect($pluginRecords.get().saffron.status).toBe('loaded')
    expect($pluginRecords.get().apricot.status).toBe('loaded')
    expect(Object.keys($pluginRecords.get())).toHaveLength(2)
  })

  it.each(['package', 'catalog'])('keeps a bundled namesake beside an enabled %s installation', async kind => {
    publishPlugin({ kind: 'bundled', id: 'ruby', name: 'Ruby', status: 'disabled' })
    const metadata: Record<string, string> = kind === 'package'
      ? { '.hermes-package.json': packageMarker('redpkg') }
      : { '.hermes-origin.json': JSON.stringify({ catalogName: 'ruby-catalog', repo: 'fruit/ruby' }) }
    if (kind === 'catalog') {
      $pluginDecisions.set({ ruby: false })
    }
    stubDisk({ ruby: { ...metadata, 'plugin.js': countingPlugin('otherRuby') } })
    await discoverRuntimePlugins()
    if (kind === 'package') {
      await enablePackageDesktopHalf('redpkg')
    } else {
      await enableCatalogDesktopPlugin('ruby-catalog')
    }
    expect($pluginRecords.get().otherRuby?.status).toBe('loaded')
    await discoverRuntimePlugins()
    expect($pluginRecords.get().ruby).toMatchObject({ kind: 'bundled', status: 'disabled' })
    expect(Object.keys($pluginRecords.get())).toHaveLength(2)
  })

  it.each([false, true])('clears cold same-name grants on uninstall (watcher first: %s)', async watcher => {
    const revoke = vi.fn()
    Object.assign(window.hermesDesktop!, { pluginFiles: { revoke } })
    grantPreviewScript('pear', 'https://example.com')
    $pluginDecisions.set({ pear: false })
    const folders: Folders = { pear: { 'plugin.js': countingPlugin('pear') } }
    stubDisk(folders)
    await discoverRuntimePlugins()
    expect(evaluated('pear')).toBe(0)
    await uninstallDiskPlugin('pear', async () => {
      delete folders.pear
      if (watcher) {
        await discoverRuntimePlugins()
      }

      return { ok: true }
    })
    expect(revoke.mock.calls).toEqual([['pear']])
    expect(hasPreviewScriptGrant('pear', 'https://example.com')).toBe(false)
  })

  it('removing a cold namesake leaves the loaded export and its grants alone', async () => {
    const revoke = vi.fn()
    Object.assign(window.hermesDesktop!, { pluginFiles: { revoke } })
    grantPreviewScript('peach', 'https://example.com')
    $pluginDecisions.set({ peach: false })
    stubDisk({ peach: { 'plugin.js': countingPlugin('cold') }, yellow: { 'plugin.js': countingPlugin('peach') } })
    await discoverRuntimePlugins()
    const row = Object.values($pluginRecords.get()).find(record => record.folder === 'peach')!
    const remove = vi.fn(async () => ({ ok: true }))
    await uninstallDiskPlugin(row.id, remove)
    expect(remove).toHaveBeenCalledWith({ name: 'peach' })
    expect($pluginRecords.get().peach.status).toBe('loaded')
    expect(hasPreviewScriptGrant('peach', 'https://example.com')).toBe(true)
    expect(revoke).not.toHaveBeenCalled()
  })

  it.each(['package', 'catalog'])('keeps a failed enable read available for %s retry', async action => {
    const id = `retry-${action}`
    const marker: Record<string, string> = action === 'package'
      ? { '.hermes-package.json': packageMarker(id) }
      : { '.hermes-origin.json': JSON.stringify({ catalogName: id, repo: 'fruit/berry' }) }
    $pluginDecisions.set({ [id]: false })
    stubDisk({ [id]: { ...marker, 'plugin.js': countingPlugin(id) } })
    await discoverRuntimePlugins()
    readFileText.mockRejectedValueOnce(new Error('permission denied'))
    await setPluginEnabled(id, true)
    expect($pluginRecords.get()[id]).toMatchObject({ status: 'disabled', error: 'permission denied' })
    expect(evaluated(id)).toBe(0)

    await (action === 'package' ? enablePackageDesktopHalf(id) : enableCatalogDesktopPlugin(id))
    expect($pluginRecords.get()[id].status).toBe('loaded')
    expect($pluginRecords.get()[id].error).toBeUndefined()
    expect(evaluated(id)).toBe(1)
  })

  it('retires a folder that vanished before enable', async () => {
    $pluginDecisions.set({ gone: false })
    stubDisk({ gone: { 'plugin.js': countingPlugin('gone') } })
    await discoverRuntimePlugins()
    stubDisk({})
    readFileText.mockRejectedValueOnce(new Error('missing'))
    await setPluginEnabled('gone', true)
    expect($pluginRecords.get().gone).toBeUndefined()
  })

  it('the Plugins tab cannot reactivate the previous module after a broken same-name save', async () => {
    const registered = vi.fn()
    vi.stubGlobal('regSwitch', registered)
    const files = { 'plugin.js': `export default {id:'linen',register(){globalThis.regSwitch()}}` }
    $pluginDecisions.set({ linen: true })
    stubDisk({ linen: files })
    await discoverRuntimePlugins()
    expect(registered).toHaveBeenCalledOnce()
    files['plugin.js'] = 'export default {'
    await discoverRuntimePlugins()
    expect($pluginDecisions.get()).toEqual({ linen: true })
    expect($pluginRecords.get().linen.status).toBe('error')
    const { toggle, restoreTab } = renderPluginSwitch(/linen/i)
    try {
      expect(toggle().getAttribute('aria-checked')).toBe('true')
      fireEvent.click(toggle())
      await vi.waitFor(() => {
        expect(toggle().getAttribute('aria-checked')).toBe('false')
        expect(toggle().hasAttribute('disabled')).toBe(false)
      })
      fireEvent.click(toggle())
      await vi.waitFor(() => expect($pluginRecords.get().linen.status).not.toBe('disabled'))
      expect(registered).toHaveBeenCalledOnce()
      expect($pluginRecords.get().linen.status).toBe('error')
    } finally {
      restoreTab()
    }
  })

  it('shows a failed enable read until the next toggle succeeds', async () => {
    $pluginDecisions.set({ denim: false })
    stubDisk({ denim: { 'plugin.js': countingPlugin('denim') } })
    await discoverRuntimePlugins()
    const { page, toggle, restoreTab } = renderPluginSwitch(/denim/i)
    try {
      readFileText.mockRejectedValueOnce(new Error('permission denied'))
      fireEvent.click(toggle())
      await page.findByText('permission denied')
      expect($pluginDecisions.get().denim).toBe(true)
      expect(toggle().getAttribute('aria-checked')).toBe('false')
      fireEvent.click(toggle())
      await vi.waitFor(() => expect(toggle().getAttribute('aria-checked')).toBe('true'))
      expect(page.queryByText('permission denied')).toBeNull()
      expect(evaluated('denim')).toBe(1)
    } finally {
      restoreTab()
    }
  })

  it.each(['zinnia', 'aster'])('shows a failed enable read only on the affected card until retry: %s', async id => {
    $pluginDecisions.set({ aster: false, zinnia: false })
    stubDisk({
      aster: {
        '.hermes-origin.json': JSON.stringify({ catalogName: 'aster', repo: 'flowers/aster' }),
        'plugin.js': countingPlugin('aster')
      },
      zinnia: { 'plugin.js': countingPlugin('zinnia') }
    })
    await discoverRuntimePlugins()
    const { page, toggle, restoreTab } = renderPluginSwitch(new RegExp(id, 'i'), 'cards')
    try {
      const neighbour = id === 'aster' ? /zinnia/i : /aster/i
      const before = evaluated(id)
      readFileText.mockRejectedValueOnce(new Error('permission denied'))
      fireEvent.click(await page.findByRole('switch', { name: new RegExp(id, 'i') }))
      const message = await page.findByText('permission denied')
      expect(toggle().closest('article')?.contains(message)).toBe(true)
      expect(page.getByRole('switch', { name: neighbour }).closest('article')?.textContent).not.toContain('permission denied')
      expect(evaluated(id)).toBe(before)

      fireEvent.click(toggle())
      await waitFor(() => expect(toggle().getAttribute('aria-checked')).toBe('true'))
      expect(toggle().closest('article')?.textContent).not.toContain('permission denied')
      expect(evaluated(id)).toBe(before + 1)
    } finally {
      restoreTab()
    }
  })

  it('ignores a late empty listing after a failed enable read and successful retry', async () => {
    $pluginDecisions.set({ cobalt: false })
    stubDisk({ cobalt: { 'plugin.js': countingPlugin('cobalt') } })
    await discoverRuntimePlugins()
    const list = readDir.getMockImplementation()!
    let release!: () => void
    readDir.mockImplementation(dir => dir === root
      ? new Promise<HermesReadDirResult>(resolve => (release = () => resolve({ entries: [] })))
      : list(dir))
    readFileText.mockRejectedValueOnce(new Error('unreadable'))
    const pending = setPluginEnabled('cobalt', true)
    await vi.waitFor(() => expect(release).toBeDefined())
    readDir.mockImplementation(list)
    await setPluginEnabled('cobalt', true)
    release()
    await pending
    expect($pluginRecords.get().cobalt?.status).toBe('loaded')
    expect(evaluated('cobalt')).toBe(1)
  })

  it('clears a failed enable read on explicit disable of an aliased plugin', async () => {
    stubDisk({ turquoise: { 'plugin.js': countingPlugin('skyblue') } })
    await discoverRuntimePlugins()
    await setPluginEnabled('skyblue', false)
    readFileText.mockRejectedValueOnce(new Error('unreadable'))
    await setPluginEnabled('skyblue', true)
    expect($pluginRecords.get().skyblue.error).toBe('unreadable')
    await setPluginEnabled('skyblue', false)
    expect($pluginRecords.get().skyblue.error).toBeUndefined()
    expect($pluginDecisions.get().turquoise).toBe(false)
  })

  function renderPluginSwitch(name: RegExp, view: 'cards' | 'detail' = 'detail') {
    const previous = [$catalogCardView.get(), $shellChoice.get(), $gatewayState.get()] as const
    queryClient.setQueryData(['public-catalog', 'plugins'], parseCatalog('plugins', view === 'cards'
      ? [{ name: 'aster', description: 'A flower', category: 'desktop', tier: 'community' }]
      : []))
    $catalogCardView.set(view === 'cards')
    $shellChoice.set(view === 'detail')
    $gatewayState.set('open')
    const page = render(createElement(QueryClientProvider, { client: queryClient },
      createElement(PluginsTab, { profile: null, query: '', onQueryChange: () => undefined })))
    const restoreTab = () => {
      cleanup()
      queryClient.clear()
      $catalogCardView.set(previous[0])
      $shellChoice.set(previous[1])
      $gatewayState.set(previous[2])
    }

    return { page, restoreTab, toggle: () => page.getByRole('switch', { name }) }
  }

  it.each(['toggle', 'catalog', 'package'])('retries the current file via %s after a broken save', async action => {
    const files = {
      'plugin.js': countingPlugin('thread'),
      [action === 'package' ? '.hermes-package.json' : '.hermes-origin.json']: action === 'package'
        ? packageMarker('loom') : JSON.stringify({ catalogName: 'loom', repo: 'weave/loom' })
    }
    $pluginDecisions.set({ thread: true })
    stubDisk({ thread: files })
    await discoverRuntimePlugins()
    files['plugin.js'] = 'export default {'
    await discoverRuntimePlugins()
    await setPluginEnabled('thread', false)
    files['plugin.js'] = countingPlugin('repaired', action.length)
    if (action === 'toggle') {
      await setPluginEnabled('thread', true)
    } else if (action === 'catalog') {
      await enableCatalogDesktopPlugin('loom')
    } else {
      await enablePackageDesktopHalf('loom')
    }
    expect($pluginRecords.get().repaired?.status).toBe('loaded')
    expect($pluginRecords.get().thread).toBeUndefined()
  })

  it('keeps bundled switches live when preferences cannot be saved', async () => {
    const deactivate = vi.fn()
    const activate = vi.fn()
    publishPlugin({ kind: 'bundled', id: 'built-in', name: 'Built-in', status: 'loaded' }, { activate, deactivate })
    const write = vi.spyOn(localStorage, 'setItem').mockImplementation(() => { throw new Error('quota') })
    try {
      await setPluginEnabled('built-in', false)
      expect(deactivate).toHaveBeenCalledOnce()
      expect($pluginRecords.get()['built-in'].status).toBe('disabled')
      expect($pluginDecisions.get()['built-in']).toBe(false)
      await setPluginEnabled('built-in', true)
      expect(activate).toHaveBeenCalledOnce()
      expect(pluginDecisions.get()['built-in']).toBe(true)
      stubDisk({ 'built-in': { 'plugin.js': countingPlugin('namesake') } })
      await discoverRuntimePlugins()
      expect(evaluated('namesake')).toBe(0)
      await setPluginEnabled('built-in', false)
      expect(pluginDecisions.get()['built-in']).toBe(false)
    } finally {
      write.mockRestore()
    }
  })

  it('a failed decision write does not turn on a disabled disk plugin', async () => {
    $pluginDecisions.set({ spool: false })
    stubDisk({ spool: { 'plugin.js': countingPlugin('spool') } })
    await discoverRuntimePlugins()
    const write = vi.spyOn(localStorage, 'setItem').mockImplementation(() => { throw new Error('quota') })
    try {
      await setPluginEnabled('spool', true)
      expect($pluginDecisions.get().spool).toBe(false)
      expect(pluginDecisions.get().spool).toBe(false)
      expect($pluginRecords.get().spool.status).toBe('disabled')
      expect(evaluated('spool')).toBe(0)
    } finally {
      write.mockRestore()
    }
  })

  it.each(['throw', 'reject', 'opt-in'])('an imported %s owner keeps its id through duplicate and repair', async mode => {
    const dispose = vi.fn()
    vi.stubGlobal('cottonDispose', dispose)
    const first = { 'plugin.js': `export default {id:'cotton',defaultEnabled:false,
      ${mode === 'reject' ? 'async' : ''} register(ctx){ctx.onDispose(globalThis.cottonDispose);throw Error('failed')}}` }
    stubDisk({ first, second: { 'plugin.js': countingPlugin('cotton') } })
    $pluginDecisions.set(mode === 'opt-in' ? { second: true } : { first: true, second: true })
    await discoverRuntimePlugins()
    expect($pluginRecords.get().cotton).toMatchObject({
      file: `${root}/first/plugin.js`, status: mode === 'opt-in' ? 'disabled' : 'error'
    })
    expect($pluginRecords.get().second.error).toContain('duplicate id')
    expect(dispose).toHaveBeenCalledTimes(mode === 'opt-in' ? 0 : 1)
    first['plugin.js'] = countingPlugin('cotton', 2)
    await discoverRuntimePlugins()
    expect($pluginRecords.get().cotton).toMatchObject({ status: 'loaded', file: `${root}/first/plugin.js` })
    expect($pluginRecords.get().second.error).toContain('duplicate id')
  })

  it.each(['catalog', 'package'])('a duplicate enabled by %s cannot replace a failed registration', async action => {
    const half: Record<string, string> = action === 'catalog'
      ? { '.hermes-origin.json': JSON.stringify({ catalogName: 'loom', repo: 'weave/loom' }) }
      : { '.hermes-package.json': packageMarker('loom') }
    stubDisk({
      first: { 'plugin.js': `export default {id:'yarn',register(){throw Error('bad yarn')}}` },
      second: { ...half, 'plugin.js': countingPlugin('yarn') }
    })
    $pluginDecisions.set({ first: true, second: false })
    await discoverRuntimePlugins()
    if (action === 'catalog') {
      await enableCatalogDesktopPlugin('loom')
    } else {
      await enablePackageDesktopHalf('loom')
    }
    expect($pluginRecords.get().yarn).toMatchObject({ file: `${root}/first/plugin.js`, status: 'error' })
    expect($pluginRecords.get().second.error).toContain('duplicate id')
  })

  it.each(['uninstall', 'recover', 'remove', 'retry'])('cleans the truncated alias row on %s', async action => {
    const revoke = vi.fn()
    Object.assign(window.hermesDesktop!, { pluginFiles: { revoke } })
    const folders: Folders = { quiltbox: { 'plugin.js': countingPlugin('quilt') }, zed: { 'plugin.js': countingPlugin('zed') } }
    stubDisk(folders)
    await discoverRuntimePlugins()
    expect($pluginRecords.get().quilt.status).toBe('loaded')
    readFileText.mockImplementationOnce(async () => ({ text: '', truncated: true }))
    await discoverRuntimePlugins()
    expect($pluginRecords.get().quiltbox.status).toBe('error')
    if (action === 'uninstall') {
      expect(await uninstallDiskPlugin('quilt', async () => ({ ok: true }))).toEqual({ ok: true })
      expect(revoke.mock.calls).toEqual([['quilt']])
    } else if (action === 'retry') {
      await setPluginEnabled('quiltbox', false)
      await setPluginEnabled('quiltbox', true)
    } else {
      if (action === 'remove') {
        delete folders.quiltbox
      }
      await discoverRuntimePlugins()
    }
    expect($pluginRecords.get().quiltbox).toBeUndefined()
    expect($pluginRecords.get().zed.status).toBe('loaded')
    expect($pluginRecords.get().quilt?.status).toBe(['recover', 'retry'].includes(action) ? 'loaded' : undefined)
  })
})
