// @vitest-environment jsdom
import { fireEvent, render } from '@testing-library/react'
import { createElement } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { PluginPageAccess } from '@/app/capabilities/plugins/plugin-page-access'
import type { HermesReadDirResult } from '@/global'
import { grantPreviewScript, hasPreviewScriptGrant } from '@/store/plugin-preview-grants'

import {
  $pluginDecisions,
  $pluginRecords,
  dropPlugin,
  enableCatalogDesktopPlugin,
  enablePackageDesktopHalf,
  pluginActive,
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

  it('only a saved choice counts as one: a package half named like an Object property keeps its default', async () => {
    const activate = vi.fn()
    publishPlugin(
      { id: 'constructor', kind: 'disk', name: 'constructor', packageName: 'constructor', status: 'disabled' },
      { activate, deactivate: () => undefined }
    )

    try {
      expect(pluginActive('constructor', false)).toBe(false)

      // The package's Agent switch, which leaves only a real saved choice alone.
      await enablePackageDesktopHalf('constructor', { keepUserChoice: true })

      expect(activate).toHaveBeenCalledTimes(1)
    } finally {
      dropPlugin('constructor')
    }
  })

  it('a module exporting a bundled id from another folder is shadowed and retired by file', async () => {
    publishPlugin({ id: 'built', kind: 'bundled', name: 'Built', status: 'loaded' })
    stubDisk({ other: { 'plugin.js': countingPlugin('built') } })

    await discoverRuntimePlugins()

    expect($pluginRecords.get().other).toBeUndefined()
    expect($pluginRecords.get()['built:disk-shadowed']).toMatchObject({ kind: 'disk', status: 'disabled' })
    stubDisk({})
    await discoverRuntimePlugins()
    expect($pluginRecords.get().built.kind).toBe('bundled')
    expect($pluginRecords.get()['built:disk-shadowed']).toBeUndefined()
  })

  it('checks a bundled namesake against the exported id when the folder is on', async () => {
    publishPlugin({ id: 'named', kind: 'bundled', name: 'Named', status: 'loaded' })
    stubDisk({ named: { 'plugin.js': countingPlugin('else-id') } })
    await discoverRuntimePlugins()
    expect($pluginRecords.get()['else-id']).toMatchObject({ status: 'loaded', folder: 'named' })
    expect($pluginRecords.get().named.kind).toBe('bundled')
  })

  it('a duplicate cannot replace the first owner even when its folder is the claimed id', async () => {
    stubDisk({ first: { 'plugin.js': countingPlugin('shared') }, shared: { 'plugin.js': countingPlugin('shared', 1) } })
    await discoverRuntimePlugins()
    expect($pluginRecords.get().shared).toMatchObject({ status: 'loaded', folder: 'first' })
    const duplicate = Object.values($pluginRecords.get()).find(row => row.name === 'shared' && row.status === 'error')
    expect(duplicate?.error).toContain('duplicate id "shared"')
    const remove = vi.fn(async () => ({ ok: true }))
    await uninstallDiskPlugin(duplicate!.id, remove)
    expect(remove).toHaveBeenCalledWith({ name: 'shared' })
    expect($pluginRecords.get().shared.status).toBe('loaded')
  })

  it.each(['apricot-tool', 'aaa-tool'])('an inert package cannot reserve the id exported by %s', async tool => {
    $pluginDecisions.set({})
    const exported = `saffron-${tool}`
    stubDisk({
      apricot: { '.hermes-package.json': packageMarker('apricot'), 'plugin.js': countingPlugin(exported) },
      [tool]: { 'plugin.js': countingPlugin('apricot') }
    })
    await discoverRuntimePlugins()
    expect($pluginRecords.get().apricot).toMatchObject({ status: 'loaded', folder: tool })
    expect(evaluated(exported)).toBe(0)
    await enablePackageDesktopHalf('apricot')
    expect($pluginRecords.get()[exported].status).toBe('loaded')
    await setPluginEnabled(exported, false)
    await enablePackageDesktopHalf('apricot', { keepUserChoice: true })
    expect($pluginRecords.get()[exported].status).toBe('disabled')
    await uninstallDiskPlugin(exported, async () => ({ ok: true }))
    expect($pluginRecords.get().apricot.status).toBe('loaded')
  })

  it('catalog enable checks the actual export of an off bundled namesake', async () => {
    publishPlugin({ id: 'ruby', kind: 'bundled', name: 'Ruby', status: 'disabled' })
    await setPluginEnabled('ruby', false)
    const origin = { catalogName: 'ruby-catalog', repo: 'https://github.com/example/example', sha: 'a'.repeat(40) }
    stubDisk({ ruby: { 'plugin.js': countingPlugin('otherRuby'), '.hermes-origin.json': JSON.stringify(origin) } })
    await discoverRuntimePlugins()
    expect(evaluated('otherRuby')).toBe(0)
    await enableCatalogDesktopPlugin('ruby-catalog')
    expect($pluginRecords.get().otherRuby).toMatchObject({ status: 'loaded', folder: 'ruby' })
    expect($pluginRecords.get().ruby.kind).toBe('bundled')
  })

  it('keeps Revoke and forgets the confirmed export on cold off uninstall', async () => {
    const files = { 'plugin.js': countingPlugin('lemon') }
    stubDisk({ 'lemon-folder': files })
    await discoverRuntimePlugins()
    grantPreviewScript('lemon', 'https://mail.example.com')
    grantPreviewScript('lemon', 'https://docs.example.com')
    await setPluginEnabled('lemon', false)

    // Restart the loader with only persisted state. Different bytes expose any accidental import.
    files['plugin.js'] = countingPlugin('lemon', 1)
    $pluginRecords.set({})
    vi.resetModules()
    const cold = await import('./runtime-loader')
    const store = await import('./plugins-store')
    await cold.discoverRuntimePlugins()
    expect(evaluated('lemon')).toBe(1)
    const row = Object.values(store.$pluginRecords.get()).find(record => record.folder === 'lemon-folder')!
    const page = render(createElement(PluginPageAccess, { plugin: row, pluginName: row.name }))
    const revoke = page.queryByRole('button', { name: 'Revoke access to https://mail.example.com' })
    expect.soft(revoke).not.toBeNull()
    if (revoke) {
      fireEvent.click(revoke)
      expect(hasPreviewScriptGrant('lemon', 'https://mail.example.com')).toBe(false)
    }
    page.unmount()
    const revokeFiles = vi.fn()
    Object.assign(window.hermesDesktop!, { pluginFiles: { revoke: revokeFiles } })
    await cold.uninstallDiskPlugin(row.id, async () => ({ ok: true }))
    expect(hasPreviewScriptGrant('lemon', 'https://docs.example.com')).toBe(false)
    expect(revokeFiles).toHaveBeenCalledWith('lemon')
  })

  it('a bundled namesake retains its toggle when an off folder is removed', async () => {
    const activate = vi.fn()
    publishPlugin(
      { id: 'built-in', kind: 'bundled', name: 'Built in', status: 'disabled' },
      { activate, deactivate: vi.fn() }
    )
    await setPluginEnabled('built-in', false)
    stubDisk({ 'built-in': { 'plugin.js': countingPlugin('elsewhere') } })

    await discoverRuntimePlugins()

    expect(evaluated('elsewhere')).toBe(0)
    expect($pluginRecords.get()['built-in'].kind).toBe('bundled')
    const off = Object.values($pluginRecords.get()).find(row => row.folder === 'built-in')!
    expect(off).toMatchObject({ name: 'built-in', kind: 'disk', status: 'disabled' })

    stubDisk({})
    await discoverRuntimePlugins()
    expect($pluginRecords.get()[off.id]).toBeUndefined()
    expect($pluginRecords.get()['built-in'].kind).toBe('bundled')
    await setPluginEnabled('built-in', true)
    expect(activate).toHaveBeenCalledOnce()
  })

  it('a plugin uninstalled while it is being turned on stays gone', async () => {
    const folders: Folders = { quick: { 'plugin.js': countingPlugin('quick') } }
    stubDisk(folders)
    await setPluginEnabled('quick', false)
    await discoverRuntimePlugins()

    let release!: () => void
    let reading!: () => void
    const held = new Promise<void>(resolve => (release = resolve))
    const reached = new Promise<void>(resolve => (reading = resolve))
    const read = readFileText.getMockImplementation()!
    readFileText.mockImplementation(async file => {
      if (file.endsWith('/quick/plugin.js')) {
        const result = await read(file)
        reading()
        await held

        return result
      }

      return read(file)
    })
    const enabling = setPluginEnabled('quick', true)
    await reached
    await uninstallDiskPlugin('quick', async () => ({ ok: true }))
    delete folders.quick
    release()
    await enabling

    expect(evaluated('quick')).toBe(0)
    expect($pluginRecords.get().quick).toBeUndefined()
  })

  it.each(['uninstall', 'replace', 'replace-fail', 'disable-fail'])('ignores a late enable after %s', async action => {
    const id = `slow-${action}`
    const register = vi.fn()
    let release!: () => void
    vi.stubGlobal('__gate', new Promise<void>(resolve => (release = resolve)))
    vi.stubGlobal('__register', register)
    const started = vi.fn()
    vi.stubGlobal('__started', started)
    const folders: Folders = {
      [id]: {
        'plugin.js': `globalThis.__started()
          await globalThis.__gate
          ${action.endsWith('fail') ? 'throw new Error("old revision")' : ''}
          export default { id: "${id}", register: globalThis.__register }`
      }
    }
    stubDisk(folders)
    await setPluginEnabled(id, false)
    await discoverRuntimePlugins()

    const enabling = setPluginEnabled(id, true)
    await vi.waitFor(() => expect(started).toHaveBeenCalledOnce())
    if (action === 'uninstall') {
      await uninstallDiskPlugin(id, async () => ({ ok: true }))
      delete folders[id]
    } else if (action === 'disable-fail') {
      await setPluginEnabled(id, false)
    } else {
      folders[id]['plugin.js'] = countingPlugin(id, 1)
      await discoverRuntimePlugins()
      expect($pluginRecords.get()[id].status).toBe('loaded')
    }
    release()
    await enabling

    expect(register).not.toHaveBeenCalled()
    if (action === 'uninstall') {
      expect($pluginRecords.get()[id]).toBeUndefined()
    } else {
      expect($pluginRecords.get()[id].status).toBe(action === 'disable-fail' ? 'disabled' : 'loaded')
    }
  })

  it.each(['removed', 'disabled'])('ignores a pending oversize read when %s', async action => {
    const folders: Folders = { hefty: { 'plugin.js': countingPlugin('hefty') } }
    stubDisk(folders)
    await setPluginEnabled('hefty', false)
    await discoverRuntimePlugins()

    let release!: () => void
    let reading!: () => void
    const held = new Promise<void>(resolve => (release = resolve))
    const reached = new Promise<void>(resolve => (reading = resolve))
    const read = readFileText.getMockImplementation()!
    readFileText.mockImplementation(async file => {
      if (file.endsWith('/hefty/plugin.js')) {
        reading()
        await held

        return { text: '', truncated: true } as unknown as { text: string }
      }

      return read(file)
    })
    const enabling = setPluginEnabled('hefty', true)
    await reached
    if (action === 'removed') {
      await uninstallDiskPlugin('hefty', async () => ({ ok: true }))
      delete folders.hefty
    } else {
      await setPluginEnabled('hefty', false)
    }
    release()
    await enabling

    expect($pluginRecords.get().hefty?.status).toBe(action === 'removed' ? undefined : 'disabled')
  })

  it('turning on a plugin whose file cannot be read right now shows the failure and can retry', async () => {
    stubDisk({ flaky: { 'plugin.js': countingPlugin('flaky') } })
    await setPluginEnabled('flaky', false)
    await discoverRuntimePlugins()

    const read = readFileText.getMockImplementation()!
    readFileText.mockImplementationOnce(async () => {
      throw new Error('EBUSY')
    })
    await setPluginEnabled('flaky', true)

    expect($pluginRecords.get().flaky).toMatchObject({ status: 'error' })

    readFileText.mockImplementation(read)
    await setPluginEnabled('flaky', true)

    expect($pluginRecords.get().flaky.status).toBe('loaded')
  })

  it('a plugin reinstalled while its old module is still evaluating keeps the new install', async () => {
    const gate = globalThis as unknown as { __release2?: () => void; __gate2?: Promise<void> }
    gate.__gate2 = new Promise<void>(resolve => (gate.__release2 = resolve))
    const folders: Folders = { again: { 'plugin.js': `${countingPlugin('again')}\nawait globalThis.__gate2` } }
    stubDisk(folders)
    await setPluginEnabled('again', false)
    await discoverRuntimePlugins()

    const enabling = setPluginEnabled('again', true)
    await vi.waitFor(() => expect(evaluated('again')).toBe(1), { timeout: 10_000 })
    await uninstallDiskPlugin('again', async () => ({ ok: true }))
    folders.again = { 'plugin.js': countingPlugin('again', 1) }
    await discoverRuntimePlugins()
    gate.__release2!()
    await enabling

    expect($pluginRecords.get().again).toMatchObject({ kind: 'disk', status: 'loaded' })
  })

  it('a read that fails after the plugin was switched back off leaves the row off', async () => {
    stubDisk({ fickle: { 'plugin.js': countingPlugin('fickle') } })
    await setPluginEnabled('fickle', false)
    await discoverRuntimePlugins()

    let fail!: () => void
    let reading!: () => void
    const failed = new Promise<void>(resolve => (fail = resolve))
    const reached = new Promise<void>(resolve => (reading = resolve))
    readFileText.mockImplementationOnce(async () => {
      reading()
      await failed
      throw new Error('EBUSY')
    })
    const enabling = setPluginEnabled('fickle', true)
    await reached
    await setPluginEnabled('fickle', false)
    fail()
    await enabling

    expect($pluginRecords.get().fickle).toMatchObject({ status: 'disabled' })
    expect($pluginRecords.get().fickle.error).toBeUndefined()
  })

  it('a read that fails after another toggle loaded the plugin leaves it loaded', async () => {
    stubDisk({ overtaken: { 'plugin.js': countingPlugin('overtaken') } })
    await setPluginEnabled('overtaken', false)
    await discoverRuntimePlugins()

    let fail!: () => void
    let reading!: () => void
    const failed = new Promise<void>(resolve => (fail = resolve))
    const reached = new Promise<void>(resolve => (reading = resolve))
    readFileText.mockImplementationOnce(async () => {
      reading()
      await failed
      throw new Error('EBUSY')
    })
    const first = setPluginEnabled('overtaken', true)
    await reached
    await setPluginEnabled('overtaken', true)
    expect($pluginRecords.get().overtaken.status).toBe('loaded')
    fail()
    await first

    expect($pluginRecords.get().overtaken).toMatchObject({ status: 'loaded' })
    expect($pluginRecords.get().overtaken.error).toBeUndefined()
  })

  it('turning a package on again retries a desktop half whose file could not be read', async () => {
    stubDisk({ retried: { '.hermes-package.json': packageMarker('retried'), 'plugin.js': countingPlugin('retried') } })
    await discoverRuntimePlugins()

    readFileText.mockImplementationOnce(async () => {
      throw new Error('EBUSY')
    })
    await enablePackageDesktopHalf('retried')
    expect($pluginRecords.get().retried.status).toBe('error')

    await enablePackageDesktopHalf('retried')

    expect($pluginRecords.get().retried.status).toBe('loaded')
  })

  it('turning on a plugin whose folder is gone retires its row', async () => {
    const folders: Folders = { vanished: { 'plugin.js': countingPlugin('vanished') } }
    stubDisk(folders)
    await setPluginEnabled('vanished', false)
    await discoverRuntimePlugins()

    delete folders.vanished
    const read = readFileText.getMockImplementation()!
    readFileText.mockImplementation(async file => {
      if (file.includes('/vanished/')) {
        throw new Error('ENOENT')
      }

      return read(file)
    })
    await setPluginEnabled('vanished', true)

    await vi.waitFor(() => expect($pluginRecords.get().vanished).toBeUndefined(), { timeout: 10_000 })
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

  it('an imported opt-in module owns its id before registration', async () => {
    stubDisk({
      first: { 'plugin.js': 'export default { id: "tangerine", defaultEnabled: false, register() {} }' },
      second: { 'plugin.js': countingPlugin('tangerine') }
    })
    await discoverRuntimePlugins()
    expect($pluginRecords.get().tangerine).toMatchObject({ file: `${root}/first/plugin.js`, status: 'disabled' })
    expect($pluginRecords.get().second.error).toContain('duplicate id')
  })

  it('disabling a confirmed export does not hand its id to a duplicate on rescan', async () => {
    const files = { 'plugin.js': countingPlugin('plum') }
    stubDisk({ plum: files, zplum: { 'plugin.js': countingPlugin('plum', 2) } })
    await discoverRuntimePlugins()
    expect($pluginRecords.get().zplum.error).toContain('duplicate id')
    await setPluginEnabled('plum', false)
    files['plugin.js'] = countingPlugin('plum', 1)
    const evaluations = evaluated('plum')
    await discoverRuntimePlugins()
    expect.soft(evaluated('plum')).toBe(evaluations)
    expect($pluginRecords.get().plum).toMatchObject({ file: `${root}/plum/plugin.js`, status: 'disabled' })
    expect($pluginRecords.get().zplum.error).toContain('duplicate id')
  })

  it('keeps legacy same-name grants revocable before first load and clears them on uninstall', async () => {
    const origin = 'https://mail.example.com'
    const revoke = vi.fn()
    Object.assign(window.hermesDesktop!, { pluginFiles: { revoke } })
    grantPreviewScript('peach', origin)
    await setPluginEnabled('peach', false)
    stubDisk({ peach: { 'plugin.js': countingPlugin('peach') } })
    await discoverRuntimePlugins()
    expect.soft(evaluated('peach')).toBe(0)
    const plugin = $pluginRecords.get().peach
    const page = render(createElement(PluginPageAccess, { plugin, pluginName: plugin.name }))
    expect.soft(page.queryByRole('button', { name: `Revoke access to ${origin}` })).not.toBeNull()
    page.unmount()
    await uninstallDiskPlugin(plugin.id, async () => ({ ok: true }))
    expect.soft(hasPreviewScriptGrant('peach', origin)).toBe(false)
    expect(revoke).toHaveBeenCalledWith('peach')
  })

  it('retiring a cold alias clears its association but leaves the current owner’s grants alone', async () => {
    const origin = 'https://mail.example.com'
    const folders: Folders = { apples: { 'plugin.js': countingPlugin('apple') } }
    stubDisk(folders)
    await discoverRuntimePlugins()
    await setPluginEnabled('apple', false)
    folders.berry = { 'plugin.js': countingPlugin('apple', 22) }
    vi.resetModules()
    const cold = await import('./runtime-loader')
    const store = await import('./plugins-store')
    await cold.discoverRuntimePlugins()
    expect(store.$pluginRecords.get().apple.folder).toBe('berry')
    grantPreviewScript('apple', origin)
    await cold.uninstallDiskPlugin('apples', async () => ({ ok: true }))
    expect(hasPreviewScriptGrant('apple', origin)).toBe(true)
    expect(store.diskGrantId(`${root}/apples/plugin.js`)).toBeNull()
  })

  it('turning on a package half that fails to load shows its error', async () => {
    stubDisk({ broken: { '.hermes-package.json': packageMarker('broken'), 'plugin.js': 'export default {}' } })
    await discoverRuntimePlugins()

    await setPluginEnabled('broken', true)

    expect($pluginRecords.get().broken).toMatchObject({ status: 'error' })
  })
})
