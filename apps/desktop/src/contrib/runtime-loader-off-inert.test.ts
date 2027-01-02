// @vitest-environment jsdom
// A desktop plugin that is turned off stays inert: its module is not evaluated at launch, rescan, file
// save or linked-source resync until the user turns it on. Drives the real watchRuntimePlugins /
// discoverRuntimePlugins and the real store; only the Electron bridge is faked.

// Transformed once at collection, not inside the first test's timeout (each launch re-imports it).
import './runtime-loader'

import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { HermesReadDirResult } from '@/global'
import { createBrowserDesktopPluginsBridge } from '@/lib/browser-desktop-plugins'
import { pageStorage } from '@/test/page-storage'

import type * as PluginsStore from './plugins-store'
import type * as RuntimeLoader from './runtime-loader'
import { routeBlobImportsToDataUrls } from './runtime-loader.test-helpers'

vi.mock('@/store/confirm', () => ({ confirm: async () => true }))
vi.mock('@/store/agent-plugins', async original => ({
  ...(await original<object>()),
  isCurrentAgentPluginRequest: () => false,
  removeAgentPlugin: async () => true
}))

type Loader = typeof RuntimeLoader
type Store = typeof PluginsStore

interface Folder {
  /** `.hermes-package.json` contents (a string: its raw text); absent = standalone plugin. */
  marker?: Record<string, unknown> | string
  /** `.hermes-origin.json` contents, for a standalone plugin installed from the catalog. */
  origin?: Record<string, unknown>
  source: string
}

const root = '/local/.hermes/desktop-plugins'
const g = globalThis as unknown as { __topLevel: string[]; __register: string[] }

/** A plugin whose TOP-LEVEL statement records that the module ran. */
const pluginSource = (id: string, extra = '') => `
globalThis.__topLevel.push(${JSON.stringify(id)});
export default {
  id: ${JSON.stringify(id)},
  name: ${JSON.stringify(`${id} name`)},
  description: ${JSON.stringify(`${id} description`)},
  capabilities: ['files'],
  ${extra}
  register() { globalThis.__register.push(${JSON.stringify(id)}) }
}
`

let folders: Record<string, Folder> = {}
/** Called after each file read, before its text is handed to the loader. */
let onRead: (file: string) => Promise<void> | void = () => undefined
/** Files whose next reads fail. */
let unreadable = new Set<string>()
let evaluations = 0
let restoreBlobs: () => void
let loader: Loader
let store: Store
const onPreviewFileChanged = vi.fn()
/** Granted folders by plugin id, as Electron keeps them. */
let fileGrants: Record<string, string[]> = {}
const reconcileDesktopPlugins = vi.fn(async () => [] as string[])

const decisionsKey = 'hermes.desktop.pluginDecisions.v2'
const saveChoices = (choices: Record<string, boolean>) =>
  window.localStorage.setItem(decisionsKey, JSON.stringify(choices))

const rows = () => store.$pluginRecords.get()
const fileOf = (name: string) => `${root}/${name}/plugin.js`

const shadowedDescription = (id: string) =>
  `Shadowed by the bundled "${id}" plugin — this folder is no longer used and can be deleted.`

/** The folder row the later of two files claiming *id* shows. */
const duplicateRow = (folder: string, id: string, ownerFile: string) => ({
  id: folder,
  name: folder,
  kind: 'disk',
  file: fileOf(folder),
  packageName: undefined,
  packageOrigin: undefined,
  status: 'error',
  error: `duplicate id "${id}", already loaded from ${ownerFile}`
})

/** A fresh loader beside a loaded bundled plugin *id*. */
async function withBundled(id: string): Promise<void> {
  vi.resetModules()
  store = await import('./plugins-store')
  store.publishPlugin({ id, name: 'Bundled', kind: 'bundled', status: 'loaded' })
  loader = await import('./runtime-loader')
}

/** A fresh app: new module graph (the loader's once-per-module watch), same persisted localStorage. */
async function launch(): Promise<void> {
  vi.resetModules()
  loader = await import('./runtime-loader')
  store = await import('./plugins-store')
  loader.watchRuntimePlugins()
  await vi.waitFor(() => expect(store.$diskPluginsScanPending.get()).toBe(false))
}

/** The fs watch firing for *path* (a save of that file). */
async function saved(path: string): Promise<void> {
  const onChange = onPreviewFileChanged.mock.calls.at(-1)![0] as (event: { id: string }) => void
  onChange({ id: `w:${path}` })
  // Let the loader's async reload chain run to completion.
  await new Promise(resolve => setTimeout(resolve, 50))
}

beforeEach(() => {
  window.localStorage.clear()
  vi.spyOn(globalThis, 'setTimeout')
  restoreBlobs = routeBlobImportsToDataUrls()
  // node caches a data: URL module, which would hide a second evaluation: every import gets its own URL.
  const toDataUrl = vi.mocked(URL.createObjectURL).getMockImplementation()!
  vi.mocked(URL.createObjectURL).mockImplementation(blob => `${toDataUrl(blob)}#${++evaluations}`)
  g.__topLevel = []
  g.__register = []
  folders = {}
  fileGrants = {}
  onRead = () => undefined
  unreadable = new Set()
  onPreviewFileChanged.mockReset()
  reconcileDesktopPlugins.mockReset()
  reconcileDesktopPlugins.mockResolvedValue([])

  const readDir = vi.fn<(path: string) => Promise<HermesReadDirResult>>(async dir => {
    if (dir === root) {
      return { entries: Object.keys(folders).map(name => ({ isDirectory: true, name, path: `${root}/${name}` })) }
    }

    const folder = folders[dir.slice(root.length + 1)]

    const names = folder
      ? [
          ...(folder.marker === undefined ? [] : ['.hermes-package.json']),
          ...(folder.origin ? ['.hermes-origin.json'] : []),
          'plugin.js'
        ]
      : []

    return { entries: names.map(name => ({ isDirectory: false, name, path: `${dir}/${name}` })) }
  })

  const readFileText = vi.fn(async (file: string) => {
    const [name, entry] = file.slice(root.length + 1).split('/')
    const folder = folders[name]

    if (!folder || unreadable.has(file)) {
      throw new Error(`cannot read ${entry}`)
    }

    const { marker, origin, source } = folder

    const text =
      entry === 'plugin.js'
        ? source
        : entry === '.hermes-origin.json'
          ? JSON.stringify(origin)
          : typeof marker === 'string'
            ? marker
            : JSON.stringify(marker)

    await onRead(file)

    return { text }
  })

  ;(window as unknown as { hermesDesktop: unknown }).hermesDesktop = {
    desktopPluginsRoot: vi.fn(async () => root),
    onPreviewFileChanged,
    pluginFiles: {
      grants: vi.fn(async (id: string) => (fileGrants[id] ?? []).map(path => ({ id: path, name: path, path }))),
      revoke: vi.fn(async (id: string) => {
        const removed = fileGrants[id]?.length ?? 0
        delete fileGrants[id]

        return { ok: true, removed }
      })
    },
    readDir,
    readFileText,
    reconcileDesktopPlugins,
    stopPreviewFileWatch: vi.fn(async () => true),
    watchDirectory: vi.fn(async () => ({ id: 'w-root' })),
    watchPreviewFile: vi.fn(async (file: string) => ({ id: `w:${file}` }))
  }
})

afterEach(() => {
  // An earlier launch must not look at the next test's folders.
  vi.mocked(globalThis.setTimeout).mock.results.forEach(({ value }) => clearTimeout(value))
  vi.mocked(globalThis.setTimeout).mockRestore()

  for (const id of Object.keys(store?.$pluginRecords.get() ?? {})) {
    loader?.unloadRuntimePlugin(id)
  }

  restoreBlobs()
  delete (window as unknown as { hermesDesktop?: unknown }).hermesDesktop
})

describe('a desktop plugin that is off waits for its switch', () => {
  it('package desktop half never turned on: not run at launch, rescan, save or resync; enabling loads it', async () => {
    const sourceDir = '/local/.hermes/plugins/pkg/desktop'

    folders = {
      pkg: {
        marker: { linked: true, package: 'pkg', source: sourceDir, sourceMtimeMs: 1 },
        source: pluginSource('pkg')
      }
    }

    await launch()

    expect(g.__topLevel).toEqual([])
    expect(store.$pluginRecords.get().pkg).toMatchObject({
      id: 'pkg',
      kind: 'disk',
      file: fileOf('pkg'),
      packageName: 'pkg',
      status: 'disabled'
    })

    await loader.discoverRuntimePlugins()
    folders.pkg.source = pluginSource('pkg', 'note: "edited",')
    await saved(fileOf('pkg'))
    reconcileDesktopPlugins.mockResolvedValue([`${root}/pkg`])
    await saved(`${sourceDir}/plugin.js`)

    expect(g.__topLevel).toEqual([])
    expect(g.__register).toEqual([])
    expect(store.$pluginRecords.get().pkg?.status).toBe('disabled')

    // The install dialog's "Enable after install" path.
    await store.enablePackageDesktopHalf('pkg')

    expect(g.__topLevel).toEqual(['pkg'])
    expect(g.__register).toEqual(['pkg'])
    expect(store.$pluginRecords.get().pkg).toEqual({
      id: 'pkg',
      name: 'pkg name',
      description: 'pkg description',
      capabilities: ['files'],
      kind: 'disk',
      file: fileOf('pkg'),
      packageName: 'pkg',
      packageOrigin: undefined,
      status: 'loaded'
    })
  })

  it('a package half whose plugin id differs from its folder ends on its own id once turned on', async () => {
    folders = { 'pkg-folder': { marker: { package: 'pkg-folder' }, source: pluginSource('half-id') } }

    await launch()

    expect(g.__topLevel).toEqual([])
    expect(store.$pluginRecords.get()['pkg-folder']).toMatchObject({ status: 'disabled', packageName: 'pkg-folder' })

    await store.setPluginEnabled('pkg-folder', true)

    expect(g.__register).toEqual(['half-id'])
    expect(store.$pluginRecords.get()['pkg-folder']).toBeUndefined()
    expect(store.$pluginRecords.get()['half-id']).toMatchObject({ status: 'loaded', packageName: 'pkg-folder' })
    expect(store.$pluginDecisions.get()).toEqual({ 'half-id': true })
  })

  it('a plugin the user switched off: not run at the next launch, rescan or save; enabling loads it', async () => {
    folders = { solo: { source: pluginSource('solo') } }

    await launch()
    expect(g.__register).toEqual(['solo'])
    const loadedRow = store.$pluginRecords.get().solo

    await store.setPluginEnabled('solo', false)
    g.__topLevel = []
    g.__register = []

    await loader.discoverRuntimePlugins()
    folders.solo.source = pluginSource('solo', 'note: "edited",')
    await saved(fileOf('solo'))

    expect(g.__topLevel).toEqual([])

    await launch()

    expect(g.__topLevel).toEqual([])
    expect(store.$pluginRecords.get().solo).toEqual({ ...loadedRow, status: 'disabled' })

    await store.setPluginEnabled('solo', true)

    expect(g.__topLevel).toEqual(['solo'])
    expect(g.__register).toEqual(['solo'])
    expect(store.$pluginRecords.get().solo).toEqual(loadedRow)
  })
})

describe('a choice holds after the plugin folder is renamed', () => {
  it('switching it off is saved under its id, though the old folder had the same one', async () => {
    folders = { old: { source: pluginSource('solo') } }
    await launch()

    folders = { renamed: { source: pluginSource('solo') } }
    await launch()
    await store.setPluginEnabled('solo', false)
    expect(store.$pluginDecisions.get()).toEqual({ solo: false })

    g.__topLevel = []
    await launch()
    expect(g.__topLevel).toEqual([])
  })
})

describe('plugins that are on (or whose state only the module knows) load as before', () => {
  it('an enabled standalone plugin loads and registers at launch', async () => {
    folders = { solo: { source: pluginSource('solo') } }

    await launch()

    expect(g.__topLevel).toEqual(['solo'])
    expect(g.__register).toEqual(['solo'])
    expect(store.$pluginRecords.get().solo).toMatchObject({ status: 'loaded', name: 'solo name' })
  })

  it('a package half the user turned on loads at launch', async () => {
    saveChoices({ pkg: true })
    folders = { pkg: { marker: { package: 'pkg' }, source: pluginSource('pkg') } }

    await launch()

    expect(g.__register).toEqual(['pkg'])
    expect(store.$pluginRecords.get().pkg).toMatchObject({ status: 'loaded', packageName: 'pkg' })
  })

  it('a standalone plugin whose own module says defaultEnabled: false is listed as off', async () => {
    folders = { shy: { source: pluginSource('shy', 'defaultEnabled: false,') } }

    await launch()
    await loader.discoverRuntimePlugins()

    expect(g.__topLevel).toEqual(['shy', 'shy'])
    expect(g.__register).toEqual([])
    expect(store.$pluginRecords.get().shy).toMatchObject({ status: 'disabled', name: 'shy name' })
  })

  it('an enabled disk copy of a bundled plugin is evaluated and shows the stale disk copy row', async () => {
    folders = { 'hermes-bots': { source: pluginSource('hermes-bots') } }
    await withBundled('hermes-bots')
    await loader.discoverRuntimePlugins()

    expect(g.__topLevel).toEqual(['hermes-bots'])
    expect(g.__register).toEqual([])
    expect(store.$pluginRecords.get()['hermes-bots']).toMatchObject({ kind: 'bundled', status: 'loaded' })
    expect(store.$pluginRecords.get()['hermes-bots:disk-shadowed']).toEqual({
      id: 'hermes-bots:disk-shadowed',
      name: 'hermes-bots name (stale disk copy)',
      description: shadowedDescription('hermes-bots'),
      kind: 'disk',
      file: fileOf('hermes-bots'),
      status: 'disabled'
    })
  })

  it('two enabled folders claiming one id: the later shows the duplicate id error on its folder row', async () => {
    folders = { a: { source: pluginSource('dup') }, b: { source: pluginSource('dup') } }

    await launch()

    expect(g.__topLevel).toEqual(['dup', 'dup'])
    expect(g.__register).toEqual(['dup'])
    expect(store.$pluginRecords.get().dup).toMatchObject({ status: 'loaded', file: fileOf('a') })
    expect(store.$pluginRecords.get().b).toEqual(duplicateRow('b', 'dup', fileOf('a')))
  })
})

describe('a desktop plugin that is off and whose id is already taken', () => {
  it('a package half named like a bundled plugin shows the stale disk copy row without running', async () => {
    folders = { 'hermes-bots': { marker: { package: 'hermes-bots' }, source: pluginSource('hermes-bots') } }
    await withBundled('hermes-bots')
    await loader.discoverRuntimePlugins()
    await loader.discoverRuntimePlugins()

    expect(g.__topLevel).toEqual([])
    expect(store.$pluginRecords.get()['hermes-bots']).toMatchObject({ kind: 'bundled', status: 'loaded' })
    expect(store.$pluginRecords.get()['hermes-bots:disk-shadowed']).toEqual({
      id: 'hermes-bots:disk-shadowed',
      name: 'hermes-bots (stale disk copy)',
      description: shadowedDescription('hermes-bots'),
      kind: 'disk',
      file: fileOf('hermes-bots'),
      status: 'disabled'
    })
  })

  it('a package half named like a plugin another folder loaded is not run and leaves that plugin alone', async () => {
    folders = {
      a: { source: pluginSource('x') },
      x: { marker: { package: 'x' }, source: `globalThis.__topLevel.push('x folder');\n${pluginSource('x')}` }
    }

    await launch()
    const owner = store.$pluginRecords.get().x

    await loader.discoverRuntimePlugins()
    folders.x.source += '\n// edited'
    await saved(fileOf('x'))

    expect(g.__topLevel).not.toContain('x folder')
    expect(g.__register).toEqual(['x', 'x'])
    expect(owner).toMatchObject({ status: 'loaded', file: fileOf('a'), name: 'x name' })
    expect(store.$pluginRecords.get().x).toEqual(owner)
    // The half is listed beside it, so it can still be turned on.
    const others = Object.values(rows()).filter(row => row.id !== 'x')
    expect(others).toEqual([expect.objectContaining({ file: fileOf('x'), packageName: 'x', status: 'disabled' })])
  })

  it('two folders with the id of a switched-off plugin are both off, and the remembered one keeps the id', async () => {
    folders = { b: { source: pluginSource('x') } }
    await launch()
    await store.setPluginEnabled('x', false)

    folders = { a: { source: pluginSource('x') }, ...folders }
    g.__topLevel = []
    await launch()

    expect(g.__topLevel).toEqual([])
    expect(rows().x).toMatchObject({ status: 'disabled', file: fileOf('b'), name: 'x name' })
    expect(rows().a).toMatchObject({ status: 'disabled', file: fileOf('a') })

    // Turning on the other one shows the duplicate id error and saves nothing.
    g.__register = []
    await store.setPluginEnabled('a', true)

    expect(g.__register).toEqual([])
    expect(rows().a).toEqual(duplicateRow('a', 'x', fileOf('b')))
    expect(rows().x).toMatchObject({ status: 'disabled', file: fileOf('b') })
    expect(Object.keys(rows())).toHaveLength(2)
    expect(store.$pluginDecisions.get()).toEqual({ x: false })

    await launch()
    expect(g.__register).toEqual([])
  })

  it.each(['a', 'z'])('a second folder %s whose id is computed gets the duplicate id error', async second => {
    folders = { m: { source: pluginSource('x') } }
    await launch()
    await store.setPluginEnabled('x', false)

    folders[second] = { source: pluginSource('x').replace('id: "x"', 'id: ["x"].join("")') }
    g.__register = []
    await launch()

    expect(rows()[second]).toEqual(duplicateRow(second, 'x', fileOf('m')))
    expect(rows().x).toMatchObject({ status: 'disabled', file: fileOf('m') })

    await store.setPluginEnabled(second, true)
    expect(g.__register).toEqual([])
    expect(store.$pluginDecisions.get()).toEqual({ x: false })
  })
})

const packageHalf = (name: string, id = name, extra = ''): Folder => ({
  marker: { package: name },
  source: pluginSource(id, extra)
})

describe('a package half with nothing remembered loads only for a choice that is its own', () => {
  it('stays off when its name is the id another folder declares, and that plugin loads', async () => {
    saveChoices({ notes: true })
    folders = { notes: packageHalf('notes', 'sample'), zeta: { source: pluginSource('notes') } }

    await launch()

    expect(g.__topLevel).toEqual(['notes'])
    expect(rows().notes).toMatchObject({ status: 'loaded', file: fileOf('zeta') })
    expect(Object.values(rows())).toContainEqual(
      expect.objectContaining({ file: fileOf('notes'), packageName: 'notes', status: 'disabled' })
    )
  })

  it('stays off when its name is the id another folder is remembered by', async () => {
    folders = {
      zeta: { source: `const make = () => 'notes'\n${pluginSource('notes').replace('id: "notes"', 'id: make()')}` }
    }
    await launch()
    await store.setPluginEnabled('notes', true)
    g.__topLevel = []

    folders.notes = { marker: { package: 'notes' }, source: `globalThis.__topLevel.push('half')\nexport default {}` }
    await launch()

    expect(g.__topLevel).toEqual(['notes'])
    expect(rows().notes).toMatchObject({ status: 'loaded', file: fileOf('zeta') })
  })

  it('stays off when its name is the id of a bundled plugin that is on, and can still be turned on', async () => {
    saveChoices({ notes: true })
    folders = { notes: packageHalf('notes', 'sample') }
    await withBundled('notes')
    await loader.discoverRuntimePlugins()

    expect(g.__topLevel).toEqual([])

    await store.enablePackageDesktopHalf('notes')

    expect(g.__register).toEqual(['sample'])
    expect(rows().sample).toMatchObject({ status: 'loaded', packageName: 'notes' })
    expect(rows().notes).toMatchObject({ kind: 'bundled', status: 'loaded' })
    expect(Object.keys(rows())).toHaveLength(2)
  })

  it('whose id differs from its folder is off once after the update, then on for good after one click', async () => {
    saveChoices({ sample: true })
    folders = { notes: packageHalf('notes', 'sample') }

    await launch()
    expect(g.__topLevel).toEqual([])
    expect(rows().notes).toMatchObject({ status: 'disabled' })

    await store.setPluginEnabled('notes', true)
    g.__register = []
    await launch()

    expect(g.__register).toEqual(['sample'])
    expect(rows().sample).toMatchObject({ status: 'loaded', packageName: 'notes' })
    expect(Object.keys(rows())).toHaveLength(1)
  })

  it('a never-loaded half does not hold on to an id a plugin loaded after it exports', async () => {
    folders = { alpha: packageHalf('alpha', 'sample'), beta: { source: pluginSource('alpha') } }

    await launch()

    expect(g.__register).toEqual(['alpha'])
    expect(rows().alpha).toMatchObject({ status: 'loaded', file: fileOf('beta') })

    await store.enablePackageDesktopHalf('alpha')

    expect(rows().sample).toMatchObject({ status: 'loaded', file: fileOf('alpha') })
    expect(rows().alpha).toMatchObject({ status: 'loaded', file: fileOf('beta') })
    expect(Object.keys(rows())).toHaveLength(2)
  })
})

describe('a standalone plugin the user switched off, with nothing remembered about its file', () => {
  it.each([
    ['its folder has that name', 'alpha', pluginSource('alpha')],
    ['the text declares that id', 'folder', pluginSource('alpha')],
    ['its export has no spaces', 'folder', pluginSource('alpha').replace('default {', 'default{')],
    [
      'a constant holds that id',
      'folder',
      pluginSource('alpha').replace('id: "alpha"', 'id: ID').replace('\n', "\nconst ID = 'alpha'\n")
    ],
    [
      'a bundler named the export',
      'folder',
      `${pluginSource('alpha').replace('export default {', 'var plugin = {')}\nvar plugin_default = plugin;\nexport { plugin_default as default }`
    ]
  ])('is not run when %s', async (_why, folder, source) => {
    saveChoices({ alpha: false })
    folders = { [folder]: { source } }

    await launch()
    await loader.discoverRuntimePlugins()

    expect(g.__topLevel).toEqual([])
    expect(Object.values(rows())).toEqual([expect.objectContaining({ file: fileOf(folder), status: 'disabled' })])

    await store.setPluginEnabled(Object.keys(rows())[0], true)

    expect(g.__register).toEqual(['alpha'])
    expect(rows().alpha).toMatchObject({ status: 'loaded' })
    expect(store.$pluginDecisions.get().alpha).toBe(true)
  })

  it('loads when its id only starts with the switched-off one', async () => {
    saveChoices({ notes: false })
    folders = { plus: { source: pluginSource('notes-plus').replace('id: "notes-plus"', 'id: "notes" + "-plus"') } }

    await launch()

    expect(g.__register).toEqual(['notes-plus'])
  })

  it('loads when the switched-off id only appears in a contribution, a string or a comment', async () => {
    saveChoices({ alpha: false })
    folders = {
      notes: {
        source: `// id: 'alpha'\nconst text = "id: 'alpha'"\n${pluginSource('notes', "panes: [{ id: 'alpha' }],")}`
      }
    }

    await launch()

    expect(g.__register).toEqual(['notes'])
  })
})

describe('a folder that cannot be told apart is not imported on that pass', () => {
  it.each([
    ['half written', '{"package":"alp'],
    ['without a package', '{}']
  ])('marker %s: listed as off, decided again by the next scan', async (_what, marker) => {
    folders = { alpha: { marker, source: pluginSource('alpha') } }

    await launch()

    expect(g.__topLevel).toEqual([])
    expect(rows().alpha).toMatchObject({ packageName: 'alpha', status: 'disabled' })

    delete folders.alpha.marker
    await loader.discoverRuntimePlugins()

    expect(g.__register).toEqual(['alpha'])
  })

  it('retries a saved-on half after a transient read error in a neighboring folder', async () => {
    saveChoices({ alpha: true })
    folders = { alpha: packageHalf('alpha'), beta: packageHalf('beta') }
    onRead = file => {
      if (file === fileOf('beta')) {
        onRead = () => undefined
        throw new Error('temporary read failure')
      }
    }

    await launch()
    await vi.waitFor(() => expect(rows().alpha?.status).toBe('loaded'), { timeout: 3_000 })
    expect(g.__register).toEqual(['alpha'])
  })

  it('an unreadable marker keeps even a half that is on from loading until it can be read', async () => {
    saveChoices({ alpha: true })
    folders = { alpha: packageHalf('alpha') }
    unreadable.add(`${root}/alpha/.hermes-package.json`)

    await launch()
    expect(g.__topLevel).toEqual([])
    expect(rows().alpha.status).toBe('disabled')

    unreadable.clear()
    // Without a rescan by hand: the loader looks again itself.
    await vi.waitFor(() => expect(g.__register).toEqual(['alpha']), { timeout: 3_000 })
  })

  it('a listing that fails', async () => {
    const readDir = vi.mocked(window.hermesDesktop.readDir)
    const list = readDir.getMockImplementation()!
    folders = { alpha: { source: pluginSource('alpha') } }
    readDir.mockImplementation(async dir => ({ ...(await list(dir)), ...(dir === root ? {} : { error: 'EIO' }) }))

    await launch()
    expect(g.__topLevel).toEqual([])

    readDir.mockImplementation(list)
    await loader.discoverRuntimePlugins()
    expect(g.__register).toEqual(['alpha'])
  })

  it.each(['package to standalone', 'standalone to package'])('a folder swapped during the read: %s', async change => {
    const half = packageHalf('alpha')
    const solo = { source: pluginSource('alpha', 'solo: true,') }
    const [before, after] = change === 'package to standalone' ? [half, solo] : [solo, half]
    folders = { alpha: before }
    onRead = file => {
      if (file === fileOf('alpha')) {
        folders.alpha = after
        onRead = () => undefined
      }
    }

    await launch()
    expect(g.__topLevel).toEqual([])
    expect(rows().alpha.status).toBe('disabled')

    await loader.discoverRuntimePlugins()
    expect(g.__register).toEqual(after === solo ? ['alpha'] : [])
  })

  it('a save after a loaded standalone folder became a package half does not run the half', async () => {
    folders = { alpha: { source: pluginSource('alpha') } }
    await launch()
    g.__topLevel = []

    folders.alpha = packageHalf('beta', 'beta')
    folders.alpha.source = pluginSource('beta')
    await saved(fileOf('alpha'))

    expect(g.__topLevel).toEqual([])
    expect(Object.values(rows())).toEqual([expect.objectContaining({ packageName: 'beta', status: 'disabled' })])
  })
})

describe('an import that is still under way', () => {
  let release: () => void

  /** A plugin whose module waits for `release()`. */
  const waiting = (id: string) => `await globalThis.__gate;\n${pluginSource(id)}`

  beforeEach(() => {
    const gate = new Promise<void>(resolve => (release = resolve))
    ;(globalThis as unknown as { __gate: Promise<void> }).__gate = gate
  })

  it.each(['toggle off', 'remove', 'replace'])('does not register after: %s', async action => {
    saveChoices({ alpha: false })
    folders = { alpha: { source: waiting('alpha') } }
    await launch()

    const before = evaluations
    const pending = store.setPluginEnabled('alpha', true)
    await vi.waitFor(() => expect(evaluations).toBeGreaterThan(before))

    if (action === 'toggle off') {
      await store.setPluginEnabled('alpha', false)
    } else if (action === 'remove') {
      delete folders.alpha
      await loader.discoverRuntimePlugins()
    } else {
      folders.alpha = { source: pluginSource('beta') }
      await loader.discoverRuntimePlugins()
    }

    release()
    await pending

    expect(g.__register).toEqual([])
    expect(Object.values(rows()).map(row => [row.id, row.status])).toEqual(
      action === 'remove' ? [] : [['alpha', 'disabled']]
    )
    expect(store.$pluginDecisions.get().alpha).toBe(false)
  })

  it('does not register a file that was replaced without the loader being told', async () => {
    folders = { alpha: { source: waiting('alpha') } }
    vi.resetModules()
    loader = await import('./runtime-loader')
    store = await import('./plugins-store')
    const before = evaluations
    const scan = loader.discoverRuntimePlugins()
    await vi.waitFor(() => expect(evaluations).toBeGreaterThan(before))

    folders.alpha = { source: pluginSource('beta') }
    release()
    await scan
    expect(g.__register).toEqual([])

    await loader.discoverRuntimePlugins()
    expect(g.__register).toEqual(['beta'])
  })
})

describe('turning on a row that was never loaded', () => {
  const origin = { catalogName: 'accent-picker', repo: 'https://github.com/NousResearch/hermes-official-plugins' }

  it('reads the file as it is then, not as it was when it was listed', async () => {
    folders = { alpha: packageHalf('alpha', 'old') }
    await launch()
    folders.alpha = packageHalf('alpha', 'new')

    await store.setPluginEnabled('alpha', true)

    expect(g.__topLevel).toEqual(['new'])
    expect(store.$pluginDecisions.get()).toEqual({ new: true })
  })

  it('Accent Picker (folder accent-picker, exports accent) as a package: enable, relaunch, switch off', async () => {
    folders = { 'accent-picker': packageHalf('accent-picker', 'accent', 'defaultEnabled: false,') }
    await launch()
    expect(g.__topLevel).toEqual([])

    await store.enablePackageDesktopHalf('accent-picker')
    expect(rows().accent).toMatchObject({ packageName: 'accent-picker', status: 'loaded' })
    expect(Object.keys(rows())).toEqual(['accent'])
    expect(store.$pluginDecisions.get()).toEqual({ accent: true })

    await launch()
    expect(rows().accent.status).toBe('loaded')

    await store.setPluginEnabled('accent', false)
    g.__topLevel = []
    await launch()
    expect(g.__topLevel).toEqual([])
    expect(rows().accent).toMatchObject({ name: 'accent name', status: 'disabled' })
  })

  it('Accent Picker from the catalog: catalog enable works on a row that was never loaded', async () => {
    saveChoices({ accent: false })
    folders = { 'accent-picker': { origin, source: pluginSource('accent', 'defaultEnabled: false,') } }
    await launch()
    expect(g.__topLevel).toEqual([])

    await store.enableCatalogDesktopPlugin('accent-picker')

    expect(rows().accent).toMatchObject({ packageOrigin: { catalogName: 'accent-picker' }, status: 'loaded' })
    expect(Object.keys(rows())).toEqual(['accent'])
    expect(store.$pluginDecisions.get()).toEqual({ accent: true })
  })

  it("a package switch that keeps the user's choice does not take a choice saved for its folder's name as its own", async () => {
    saveChoices({ notes: true })
    folders = { notes: packageHalf('notes', 'sample') }
    await launch()

    await store.enablePackageDesktopHalf('notes', { keepUserChoice: true })
    expect(g.__register).toEqual(['sample'])
  })

  it("a package switch that keeps the user's choice leaves a half they switched off alone", async () => {
    saveChoices({ accent: false })
    folders = { 'accent-picker': packageHalf('accent-picker', 'accent') }
    await launch()

    await store.enablePackageDesktopHalf('accent-picker', { keepUserChoice: true })
    expect(g.__topLevel).toEqual([])

    await store.enablePackageDesktopHalf('accent-picker')
    expect(g.__register).toEqual(['accent'])
  })

  it.each(['read', 'load'])('a failed %s shows on the row, and the switch tries again', async kind => {
    folders = { alpha: packageHalf('alpha', 'sample') }
    const good = folders.alpha.source
    await launch()

    if (kind === 'read') {
      unreadable.add(fileOf('alpha'))
    } else {
      folders.alpha.source = 'export default {'
    }

    await store.setPluginEnabled('alpha', true)
    expect(rows().alpha).toMatchObject({ packageName: 'alpha', status: 'error' })
    expect(rows().alpha.error).toBeTruthy()

    unreadable.clear()
    folders.alpha.source = good
    await store.setPluginEnabled('alpha', false)
    expect(rows().alpha.status).toBe('disabled')
    await store.setPluginEnabled('alpha', true)

    expect(rows().sample).toMatchObject({ status: 'loaded' })
    expect(rows().sample.error).toBeUndefined()
    expect(Object.keys(rows())).toHaveLength(1)
  })
})

describe('the other ways a plugin reaches the loader', () => {
  it('a new folder found by the root watch', async () => {
    await launch()
    folders = { alpha: packageHalf('alpha'), beta: { source: pluginSource('beta') } }

    const onChange = onPreviewFileChanged.mock.calls.at(-1)![0] as (event: { id: string }) => void
    onChange({ id: 'w-root' })
    await vi.waitFor(() => expect(rows().beta?.status).toBe('loaded'))

    expect(g.__topLevel).toEqual(['beta'])
    expect(rows().alpha.status).toBe('disabled')
  })

  it('the Webapp, which reads the folder over HTTP', async () => {
    const files = { readDir: window.hermesDesktop.readDir, readFileText: window.hermesDesktop.readFileText }

    const api = async ({ path }: { path: string }) => {
      const url = new URL(path, 'http://localhost')
      const target = url.searchParams.get('path')!

      return url.pathname.endsWith('/root')
        ? { root }
        : url.pathname.endsWith('/list')
          ? files.readDir(target)
          : files.readFileText(target)
    }

    Object.assign(window.hermesDesktop, createBrowserDesktopPluginsBridge({ api: api as never, files }))
    folders = { alpha: packageHalf('alpha'), beta: { source: pluginSource('beta') } }

    await launch()
    await loader.discoverRuntimePlugins()

    expect(g.__topLevel).toEqual(['beta', 'beta'])
    expect(rows().alpha.status).toBe('disabled')

    await store.setPluginEnabled('alpha', true)
    expect(g.__register).toContain('alpha')
  })

  it('uninstalling a row that was never loaded removes its folder and leaves its namesake', async () => {
    saveChoices({ alpha: false })
    folders = { alpha: { source: pluginSource('sample') }, beta: { source: pluginSource('alpha') } }
    await launch()
    await store.setPluginEnabled(Object.values(rows()).find(row => row.file === fileOf('beta'))!.id, true)
    const row = Object.values(rows()).find(record => record.file === fileOf('alpha'))!
    const remove = vi.fn(async () => ({ ok: true }))

    expect(await loader.uninstallDiskPlugin(row.id, remove)).toEqual({ ok: true })

    expect(remove).toHaveBeenCalledWith({ name: 'alpha' })
    expect(rows().alpha).toMatchObject({ file: fileOf('beta'), status: 'loaded' })
    expect(Object.keys(rows())).toEqual(['alpha'])
  })
})

describe('a folder whose file now declares another id', () => {
  /** `folder` loaded as alpha, then switched to *source*, a package's half when *half*. */
  const replaceWith = (source: string, half = false) => {
    g.__topLevel = []
    g.__register = []
    folders.folder = { source, ...(half ? { marker: { package: 'folder' } } : {}) }
  }

  const resync = async () => {
    const sourceDir = '/local/.hermes/plugins/folder/desktop'
    folders.folder.marker = { linked: true, package: 'folder', source: sourceDir }
    reconcileDesktopPlugins.mockResolvedValue([`${root}/folder`])
    await loader.discoverRuntimePlugins()
    folders.folder.source += '\n// edited'
    await saved(`${sourceDir}/plugin.js`)
  }

  const ways: Record<string, () => Promise<void>> = {
    launch,
    rescan: () => loader.discoverRuntimePlugins(),
    save: () => saved(fileOf('folder')),
    'source resync': resync
  }

  it.each(Object.keys(ways))('keeps a plugin that was switched off waiting for its switch: %s', async way => {
    saveChoices({ beta: false })
    folders = { folder: { source: pluginSource('alpha') } }
    await launch()
    expect(g.__register).toEqual(['alpha'])

    replaceWith(pluginSource('beta'))
    await ways[way]()
    await launch()

    expect(g.__topLevel).toEqual([])
    expect(Object.values(rows())).toEqual([expect.objectContaining({ id: 'folder', status: 'disabled' })])
    expect(store.$pluginDecisions.get()).toEqual({ beta: false })

    await store.setPluginEnabled('folder', true)
    expect(g.__register).toEqual(['beta'])
    expect(store.$pluginDecisions.get()).toEqual({ beta: true })
  })

  it.each(['alpha', 'folder'])('a package half does not go by the saved on of the earlier id (%s)', async id => {
    saveChoices({ [id]: true })
    folders = { folder: { source: pluginSource(id) } }
    await launch()

    replaceWith(pluginSource('beta'), true)
    await loader.discoverRuntimePlugins()
    await launch()
    expect(g.__topLevel).toEqual([])

    // Back to the earlier plugin: its choice still holds.
    replaceWith(pluginSource(id), true)
    await loader.discoverRuntimePlugins()
    expect(g.__register).toEqual([id])
  })

  it('a package half whose id cannot be read goes by the id it exported', async () => {
    saveChoices({ alpha: true })
    folders = { folder: { source: pluginSource('alpha') } }
    await launch()

    replaceWith(pluginSource('alpha').replace('id: "alpha"', "id: ['alpha'].join('')"), true)
    await loader.discoverRuntimePlugins()
    expect(g.__register).toEqual(['alpha'])
  })

  it.each(['before', 'after'])(
    'the package switch keeps the saved off, for a file replaced %s the scan',
    async when => {
      saveChoices({ alpha: true, beta: false })
      folders = { folder: { source: pluginSource('alpha') } }
      await launch()
      replaceWith(pluginSource(when === 'before' ? 'beta' : 'notes'), true)
      await loader.discoverRuntimePlugins()
      folders.folder.source = pluginSource('beta')

      await store.enablePackageDesktopHalf('folder', { keepUserChoice: true })

      expect(g.__topLevel).toEqual([])
      expect(store.$pluginDecisions.get()).toEqual({ alpha: true, beta: false })
    }
  )

  it.each(['beta', 'computed beta'])(
    'a switch-on that failed ends when the file holds another plugin: %s',
    async next => {
      saveChoices({ beta: false })
      folders = { folder: packageHalf('folder', 'alpha', 'broken: missing(),') }
      await launch()
      await store.setPluginEnabled('folder', true)
      expect(rows().folder.status).toBe('error')

      replaceWith(
        next === 'beta' ? pluginSource('beta') : pluginSource('beta').replace('id: "beta"', "id: ['beta'][0]"),
        true
      )
      await saved(fileOf('folder'))

      expect(g.__topLevel).toEqual([])
      expect(rows().folder.status).toBe('disabled')
      expect(store.$pluginDecisions.get()).toEqual({ beta: false })

      await store.setPluginEnabled('folder', true)
      expect(g.__register).toEqual(['beta'])
    }
  )

  it('a switch-on that failed goes on when the same plugin is repaired', async () => {
    folders = { folder: packageHalf('folder', 'alpha', 'broken: missing(),') }
    await launch()
    await store.setPluginEnabled('folder', true)

    replaceWith(pluginSource('alpha'), true)
    await saved(fileOf('folder'))
    expect(g.__register).toEqual(['alpha'])
  })

  it('a failed switch-on saves no choice for the earlier id', async () => {
    saveChoices({ beta: false })
    folders = { folder: { source: pluginSource('alpha') } }
    await launch()
    await store.setPluginEnabled('alpha', false)
    replaceWith(pluginSource('beta', 'broken: missing(),'))
    await loader.discoverRuntimePlugins()

    await store.setPluginEnabled('folder', true)
    expect(rows().folder.status).toBe('error')
    expect(store.$pluginDecisions.get()).toEqual({ alpha: false, beta: false })
  })

  it('its earlier id is free for another folder', async () => {
    saveChoices({ beta: false })
    folders = { alpha: { source: pluginSource('alpha') } }
    await launch()
    folders = { alpha: { source: pluginSource('beta') }, zeta: { source: pluginSource('alpha') } }
    g.__register = []
    await launch()

    expect(g.__register).toEqual(['alpha'])
    expect(rows().alpha).toMatchObject({ file: fileOf('zeta'), status: 'loaded' })
  })

  it('uninstalling it clears the access of the plugin that is in it', async () => {
    saveChoices({ beta: false })
    fileGrants = { beta: ['/vault'], notes: ['/notes'] }
    folders = { folder: { source: pluginSource('alpha') }, notes: { source: pluginSource('notes') } }
    await launch()
    replaceWith(pluginSource('beta'))
    await loader.discoverRuntimePlugins()

    expect(await loader.uninstallDiskPlugin('folder', async () => ({ ok: true }))).toEqual({ ok: true })
    expect(fileGrants).toEqual({ notes: ['/notes'] })
  })
})

describe('a folder that stays unreadable or keeps changing', () => {
  const alphaReads = () =>
    vi.mocked(window.hermesDesktop.readFileText).mock.calls.filter(([file]) => file === fileOf('alpha')).length

  /** Run the loader's own next look, without its wait. */
  async function runRetries(limit = 12): Promise<number> {
    for (let count = 0; count < limit; count += 1) {
      const calls = vi.mocked(globalThis.setTimeout).mock.calls
      const at = calls.findLastIndex(([, delay]) => delay === 1_000)

      if (at < 0) {
        return count
      }

      clearTimeout(vi.mocked(globalThis.setTimeout).mock.results[at].value)
      const look = calls[at][0] as () => Promise<void>
      vi.mocked(globalThis.setTimeout).mockClear()
      await look()
    }

    return limit
  }

  it('is read again five times, then by the next rescan', async () => {
    saveChoices({ alpha: true })
    folders = { alpha: packageHalf('alpha') }
    unreadable.add(`${root}/alpha/.hermes-package.json`)
    await launch()
    expect(await runRetries()).toBe(5)

    const before = alphaReads()
    const row = rows().alpha
    const onChange = onPreviewFileChanged.mock.calls.at(-1)![0] as (event: { id: string }) => void
    onChange({ id: 'w-root' })
    await new Promise(resolve => setTimeout(resolve, 50))
    expect(alphaReads()).toBe(before)
    expect(rows().alpha).toBe(row)

    unreadable.clear()
    await loader.discoverRuntimePlugins()
    expect(g.__register).toEqual(['alpha'])
  })

  it('is loaded again five times while every load finds it changed', async () => {
    folders = { alpha: { source: pluginSource('alpha') } }
    let edits = 0
    onRead = file => {
      if (file === fileOf('alpha')) {
        folders.alpha = { source: `${pluginSource('alpha')}// ${(edits += 1)}` }
      }
    }

    await launch()
    expect(await runRetries()).toBe(5)
    expect(g.__register).toEqual([])
  })
})

/** A plugin whose id only its module can tell. */
const computed = (id: string) => pluginSource(id).replace(`id: "${id}"`, `id: ['${id}'].join('')`)

describe("a package switch that keeps the user's choice, for a half whose id is computed", () => {
  const half = (id: string) => ({ marker: { package: 'picker' }, source: computed(id) })

  it('leaves it off while a saved off belongs to no known plugin; its own switch turns it on', async () => {
    saveChoices({ accent: false })
    folders = { picker: half('accent') }
    await launch()

    await store.enablePackageDesktopHalf('picker', { keepUserChoice: true })
    expect(g.__topLevel).toEqual([])
    expect(store.$pluginDecisions.get()).toEqual({ accent: false })

    await store.setPluginEnabled('picker', true)
    expect(g.__register).toEqual(['accent'])
  })

  it.each(['no choice is saved', 'every saved off is a known plugin'])('turns it on when %s', async when => {
    folders = { picker: half('accent') }

    if (when !== 'no choice is saved') {
      saveChoices({ notes: false })
      folders.notes = { source: pluginSource('notes') }
    }

    await launch()
    await store.enablePackageDesktopHalf('picker', { keepUserChoice: true })
    expect(g.__register).toEqual(['accent'])
  })
})

describe('what uninstalling a plugin that is off clears', () => {
  const rowOf = (folder: string) => Object.values(rows()).find(row => row.file === fileOf(folder))!
  const revoke = () => vi.mocked(window.hermesDesktop.pluginFiles!.revoke)
  const uninstall = (folder: string) => loader.uninstallDiskPlugin(rowOf(folder).id, async () => ({ ok: true }))

  /** The Plugins page's uninstall of a package. *stays*: another profile still has it. */
  async function uninstallPackage(name: string, stays = false): Promise<void> {
    const { runAgentPluginUninstall } = await import('@/app/capabilities/plugins/plugin-uninstall')
    const files = await import('./plugin-files')
    const settled = vi.spyOn(files, 'revokeGrantsIfUninstalled')
    const copy = new Proxy({}, { get: () => () => '' }) as never
    const target = { owner: undefined, scope: null, scopeLabel: '' }
    reconcileDesktopPlugins.mockImplementation(async () => {
      if (!stays) {
        delete folders[name]
      }

      return []
    })

    await runAgentPluginUninstall((async () => ({})) as never, { key: name, name }, rowOf(name), target, copy)
    await vi.waitFor(() => expect(settled).toHaveBeenCalled())
    await settled.mock.results[0].value
    settled.mockRestore()
  }

  it.each([true, false])(
    'a package half named after its folder: the folders of the id it exports (saved choice %s)',
    async on => {
      saveChoices({ accent: on })
      fileGrants = { accent: ['/vault'], notes: ['/notes'] }
      folders = { 'accent-picker': packageHalf('accent-picker', 'accent'), notes: { source: pluginSource('notes') } }
      await launch()
      expect(rowOf('accent-picker').id).toBe('accent-picker')

      await uninstallPackage('accent-picker')

      expect(rows().accent).toBeUndefined()
      expect(fileGrants).toEqual({ notes: ['/notes'] })
    }
  )

  it('a package half another profile still installs keeps its folders', async () => {
    fileGrants = { accent: ['/vault'] }
    folders = { 'accent-picker': packageHalf('accent-picker', 'accent') }
    await launch()

    await uninstallPackage('accent-picker', true)

    expect(rowOf('accent-picker')).toBeDefined()
    expect(fileGrants).toEqual({ accent: ['/vault'] })
  })

  it('a standalone plugin whose id is computed: the folders under the name its choice is saved by', async () => {
    saveChoices({ alpha: false })
    fileGrants = { alpha: ['/vault'], notes: ['/notes'] }
    folders = { alpha: { source: computed('alpha') }, notes: { source: pluginSource('notes') } }
    await launch()

    expect(await uninstall('alpha')).toEqual({ ok: true })
    expect(fileGrants).toEqual({ notes: ['/notes'] })
  })

  it('a computed id is not guessed when another folder declares the id its folder is named by', async () => {
    saveChoices({ alpha: false })
    fileGrants = { alpha: ['/vault'] }
    folders = { alpha: { source: computed('sample') }, beta: { source: pluginSource('alpha') } }
    await launch()

    expect(await uninstall('alpha')).toEqual({ ok: true })
    expect(revoke()).not.toHaveBeenCalled()

    // The one that is left is known by its id.
    expect(await uninstall('beta')).toEqual({ ok: true })
    expect(fileGrants).toEqual({})
  })

  it.each(['closed', 'open'])('a plugin whose folder was renamed while the app was %s', async app => {
    fileGrants = { solo: ['/vault'] }
    folders = { old: { source: pluginSource('solo') } }
    await launch()
    await store.setPluginEnabled('solo', false)

    folders = { renamed: { source: pluginSource('solo') } }
    await (app === 'closed' ? launch() : loader.discoverRuntimePlugins())

    expect(await uninstall('renamed')).toEqual({ ok: true })
    expect(fileGrants).toEqual({})
    expect(store.diskPluginFolders()).toEqual({})
  })

  it.each(['its own', 'a duplicate'])('a bundled plugin keeps its folders when %s disk copy goes', async kind => {
    saveChoices({ kan: false })
    fileGrants = { kan: ['/vault'] }
    folders = { kan: { source: kind === 'its own' ? pluginSource('kan') : computed('kan') } }
    await withBundled('kan')
    await loader.discoverRuntimePlugins()

    expect(await uninstall('kan')).toEqual({ ok: true })
    expect(fileGrants).toEqual({ kan: ['/vault'] })
  })
})

describe('access that is left when the id of a removed plugin cannot be told', () => {
  const pagesKey = 'hermes.desktop.pluginPreviewScriptGrants.v1'
  const page = 'https://example.com'
  const savePages = (...ids: string[]) =>
    window.localStorage.setItem(pagesKey, JSON.stringify(Object.fromEntries(ids.map(id => [id, [page]]))))
  const pages = () => Object.keys(JSON.parse(window.localStorage.getItem(pagesKey) ?? '{}'))
  const half = (source: string) => ({ marker: { package: 'picker' }, source })
  const notices = async () => {
    const { $notifications } = await import('@/store/notifications')

    return $notifications.get().filter(notice => notice.kind !== 'success')
  }

  /** The Plugins page's own uninstall of `picker`. *stays*: another profile still has the package. */
  async function uninstall(kind: 'package' | 'plugin', stays = false): Promise<void> {
    const page = await import('@/app/capabilities/plugins/plugin-uninstall')
    const { en } = await import('@/i18n/en')
    const row = Object.values(rows()).find(record => record.file === fileOf('picker'))!
    const request = (async () => ({})) as never

    if (kind === 'package') {
      reconcileDesktopPlugins.mockImplementation(async () => {
        if (!stays) {
          delete folders.picker
        }

        return []
      })
      const target = { owner: undefined, scope: null, scopeLabel: 'default' }
      await page.runAgentPluginUninstall(request, { key: 'picker', name: 'picker' }, row, target, en.skills.plugins)
    } else {
      window.hermesDesktop.removeDesktopPlugin = async () => {
        delete folders.picker

        return { ok: true }
      }
      await page.runDesktopPluginUninstall(request, row, null, en.skills.plugins)
    }

    // The rescan and the lookup after it are not awaited by the page.
    await new Promise(resolve => setTimeout(resolve, 80))
    expect(Object.values(rows()).some(record => record.file === fileOf('picker'))).toBe(stays)
  }

  it.each([
    ['package', true],
    ['package', false],
    ['plugin', false]
  ] as const)('%s, saved choice %s: one notice, whose button clears exactly that access', async (kind, on) => {
    // A standalone plugin that is off and unknown: its choice was saved under its folder's name.
    saveChoices({ accent: on, notes: true, ...(kind === 'plugin' ? { picker: false } : {}) })
    fileGrants = { accent: ['/vault'], notes: ['/notes'] }
    savePages('accent', 'notes')
    folders = {
      notes: { source: pluginSource('notes') },
      picker: kind === 'package' ? half(computed('accent')) : { source: computed('accent') }
    }
    await launch()
    await uninstall(kind)

    const [notice, ...others] = await notices()
    expect(others).toEqual([])
    expect(notice.message).toContain('accent')
    expect(notice.message).not.toContain('notes')
    expect(notice.message).not.toContain('may belong')
    expect(notice.detail).toContain('/vault')
    expect(notice.detail).toContain(page)
    expect(fileGrants).toEqual({ accent: ['/vault'], notes: ['/notes'] })
    expect(pages()).toEqual(['accent', 'notes'])

    notice.action!.onClick()
    await vi.waitFor(() => expect(fileGrants).toEqual({ notes: ['/notes'] }))
    await vi.waitFor(() => expect(pages()).toEqual(['notes']))
  })

  it('says it may belong to another plugin when one of those cannot be told either', async () => {
    saveChoices({ accent: true })
    fileGrants = { accent: ['/vault'] }
    folders = { other: { marker: { package: 'other' }, source: computed('sample') }, picker: half(computed('accent')) }
    await launch()
    await uninstall('package')

    const [notice] = await notices()
    expect(notice.message).toContain('may belong')
    expect(fileGrants).toEqual({ accent: ['/vault'] })
  })

  it('the button leaves access alone that an installed plugin has by then', async () => {
    saveChoices({ accent: true })
    savePages('accent')
    folders = { picker: half(computed('accent')) }
    await launch()
    await uninstall('package')
    const [notice] = await notices()

    folders = { again: { source: pluginSource('accent') } }
    await loader.discoverRuntimePlugins()
    notice.action!.onClick()
    await new Promise(resolve => setTimeout(resolve, 20))
    expect(pages()).toEqual(['accent'])
  })

  /** Hold the read of `notes`, an installed plugin that is on, until `release()`. */
  function holdNotes(): () => void {
    let release = () => undefined as void
    const gate = new Promise<void>(resolve => (release = resolve))
    onRead = file => (file === fileOf('notes') ? gate : undefined)

    return release
  }

  it('waits for the first scan to finish before it says what is left', async () => {
    saveChoices({ accent: true, notes: true })
    fileGrants = { accent: ['/vault'], notes: ['/notes'] }
    savePages('accent', 'notes')
    folders = { alpha: { source: computed('sample') }, notes: { source: pluginSource('notes') } }
    const release = holdNotes()
    vi.resetModules()
    loader = await import('./runtime-loader')
    store = await import('./plugins-store')
    loader.watchRuntimePlugins()
    await vi.waitFor(() => expect(rows().sample?.status).toBe('loaded'))

    const { offerUnclaimedAccess } = await import('./unclaimed-plugin-access')
    const offered = offerUnclaimedAccess(fileOf('gone'), 'picker')
    await new Promise(resolve => setTimeout(resolve, 20))
    expect(await notices()).toEqual([])

    release()
    await offered
    const [notice] = await notices()
    expect(notice.message).toContain('accent')
    expect(notice.message).not.toContain('notes')
    expect(notice.message).not.toContain('may belong')
    notice.action!.onClick()
    await vi.waitFor(() => expect(pages()).toEqual(['notes']))
    await vi.waitFor(() => expect(fileGrants).toEqual({ notes: ['/notes'] }))
  })

  it.each(['click', 'retry'])('the button waits for a scan that finds a plugin with that access: %s', async kind => {
    saveChoices({ accent: true, notes: true })
    fileGrants = { accent: ['/vault'], notes: ['/notes'] }
    savePages('accent', 'notes')
    folders = { picker: half(computed('accent')) }
    await launch()
    await uninstall('package')
    let [notice] = await notices()
    expect(notice.message).toContain('notes')

    if (kind === 'retry') {
      vi.mocked(window.hermesDesktop.pluginFiles!.revoke).mockRejectedValueOnce(new Error('disk full'))
      notice.action!.onClick()
      await vi.waitFor(async () => expect((await notices())[0]?.kind).toBe('error'))
      ;[notice] = await notices()
    }

    folders = { notes: { source: pluginSource('notes') } }
    const release = holdNotes()
    const scan = loader.discoverRuntimePlugins()
    notice.action!.onClick()
    await new Promise(resolve => setTimeout(resolve, 20))
    release()
    await scan
    await vi.waitFor(() => expect(fileGrants).toEqual({ notes: ['/notes'] }))
    await new Promise(resolve => setTimeout(resolve, 20))
    expect(fileGrants).toEqual({ notes: ['/notes'] })
    expect(pages()).toEqual(['notes'])
  })

  it('looks again before each id, so a plugin that is added meanwhile keeps its access', async () => {
    saveChoices({ accent: true, notes: true })
    fileGrants = { accent: ['/vault'], notes: ['/notes'] }
    folders = { picker: half(computed('accent')) }
    await launch()
    await uninstall('package')
    const [notice] = await notices()

    vi.mocked(window.hermesDesktop.pluginFiles!.revoke).mockImplementationOnce(async id => {
      delete fileGrants[id]
      folders = { notes: { source: pluginSource('notes') } }
      await loader.discoverRuntimePlugins()

      return { ok: true, removed: 1 }
    })
    notice.action!.onClick()
    await new Promise(resolve => setTimeout(resolve, 80))
    expect(fileGrants).toEqual({ notes: ['/notes'] })
  })

  it('a scan that does not end: the notice says it is not certain, and the button clears nothing', async () => {
    saveChoices({ accent: true })
    fileGrants = { accent: ['/vault'] }
    savePages('accent')
    folders = { picker: half(computed('accent')) }
    await launch()
    await uninstall('package')
    const { $notifications } = await import('@/store/notifications')
    const { offerUnclaimedAccess } = await import('./unclaimed-plugin-access')
    $notifications.set([])

    folders = { notes: { source: pluginSource('notes') } }
    const release = holdNotes()
    const scan = loader.discoverRuntimePlugins()

    /** Run the loader's wait for the scan to its end. */
    const waitOut = async () => {
      const timers = vi.mocked(globalThis.setTimeout).mock.calls
      await vi.waitFor(() => expect(timers.some(([, delay]) => delay === 30_000)).toBe(true))
      timers.filter(([, delay]) => delay === 30_000).forEach(([ring]) => (ring as () => void)())
      vi.mocked(globalThis.setTimeout).mockClear()
    }

    const offered = offerUnclaimedAccess(fileOf('picker'), 'picker')
    await waitOut()
    await offered
    const [notice] = await notices()
    expect(notice.message).toContain('may belong')

    notice.action!.onClick()
    await waitOut()
    await vi.waitFor(async () => expect((await notices())[0]?.kind).toBe('error'))
    expect(fileGrants).toEqual({ accent: ['/vault'] })
    expect(pages()).toEqual(['accent'])

    release()
    await scan
  })

  it.each(['package', 'plugin'] as const)(
    'a %s whose id was only read from its text, beside one whose id is unknown: the notice instead',
    async kind => {
      saveChoices({ accent: false })
      fileGrants = { accent: ['/vault'] }
      savePages('accent')
      folders = {
        other: { marker: { package: 'other' }, source: computed('accent') },
        picker: kind === 'package' ? half(pluginSource('accent')) : { source: pluginSource('accent') }
      }
      await launch()
      await uninstall(kind)

      const [notice] = await notices()
      expect(notice.message).toContain('may belong')
      expect(fileGrants).toEqual({ accent: ['/vault'] })
      expect(pages()).toEqual(['accent'])

      notice.action!.onClick()
      await vi.waitFor(() => expect(fileGrants).toEqual({}))
      expect(pages()).toEqual([])
    }
  )

  describe.each(['package', 'plugin'] as const)('a %s whose file declares another id than it exported before', kind => {
    /** `picker` exported alpha and was switched off; its file declares beta, which is off as well. */
    async function replaced(others: typeof folders = {}): Promise<void> {
      const picker = (id: string) => (kind === 'package' ? half(pluginSource(id)) : { source: pluginSource(id) })
      saveChoices({ beta: false, old: false })
      fileGrants = { alpha: ['/vault'], beta: ['/beta'], old: ['/old'] }
      savePages('alpha', 'beta', 'old')
      folders = { picker: picker('alpha') }
      await launch()

      if (kind === 'package') {
        await store.setPluginEnabled('picker', true)
      }

      expect(g.__register).toEqual(['alpha'])
      await store.setPluginEnabled('alpha', false)

      folders = { picker: picker('beta'), ...others }
      await loader.discoverRuntimePlugins()
      expect(g.__register).not.toContain('beta')
    }

    it('its own access is cleared, and one notice offers what is left under the earlier id', async () => {
      await replaced()
      await uninstall(kind)

      const [notice, ...others] = await notices()
      expect(others).toEqual([])
      expect(notice.message).toContain('saved for: alpha.')
      expect(notice.message).not.toContain('may belong')
      expect(notice.detail).toBe(`/vault\n${page}`)
      expect(fileGrants).toEqual({ alpha: ['/vault'], old: ['/old'] })
      expect(pages()).toEqual(['alpha', 'old'])

      notice.action!.onClick()
      await vi.waitFor(() => expect(fileGrants).toEqual({ old: ['/old'] }))
      expect(pages()).toEqual(['old'])
    })

    it('the notice says it may belong to another plugin when the id of one cannot be told', async () => {
      await replaced({ other: { marker: { package: 'other' }, source: computed('sample') } })
      await uninstall(kind)

      const [notice] = await notices()
      expect(notice.message).toContain('alpha')
      expect(notice.message).toContain('may belong')
      expect(fileGrants.alpha).toEqual(['/vault'])
    })

    it('no notice when the earlier id is that of another installed plugin by now', async () => {
      await replaced({ zeta: { source: pluginSource('alpha') } })
      await uninstall(kind)

      expect(await notices()).toEqual([])
      expect(fileGrants).toEqual({ alpha: ['/vault'], old: ['/old'] })
      expect(pages()).toEqual(['alpha', 'old'])
    })
  })

  it.each(['known', 'unknown'])('the earlier id had no saved choice, and the id of another plugin is %s', async id => {
    saveChoices({ beta: false })
    fileGrants = { alpha: ['/vault'] }
    folders = { picker: { source: pluginSource('alpha') } }
    await launch()
    folders = {
      other: { marker: { package: 'other' }, source: id === 'known' ? pluginSource('other') : computed('sample') },
      picker: { source: pluginSource('beta') }
    }
    await loader.discoverRuntimePlugins()
    await uninstall('plugin')

    const [notice] = await notices()
    expect(notice.message).toContain('saved for: alpha.')
    expect(notice.message.includes('may belong')).toBe(id === 'unknown')
    expect(fileGrants).toEqual({ alpha: ['/vault'] })
  })

  it('a revoke that fails is reported, with the button to try again', async () => {
    saveChoices({ accent: true })
    fileGrants = { accent: ['/vault'] }
    folders = { picker: half(computed('accent')) }
    await launch()
    await uninstall('package')

    vi.mocked(window.hermesDesktop.pluginFiles!.revoke).mockRejectedValueOnce(new Error('disk full'))
    ;(await notices())[0].action!.onClick()
    await vi.waitFor(async () => expect((await notices())[0]?.kind).toBe('error'))
    ;(await notices())[0].action!.onClick()
    await vi.waitFor(() => expect(fileGrants).toEqual({}))
  })

  it.each<{ access?: string[]; left: string[]; source: string; stays?: boolean; when: string }>([
    { left: [], source: pluginSource('accent'), when: 'its id is a literal' },
    { left: ['accent'], source: computed('accent'), stays: true, when: 'another profile still installs it' },
    { access: [], left: [], source: computed('accent'), when: 'no access is saved' },
    { access: ['kan'], left: ['kan'], source: computed('accent'), when: 'the access is that of a bundled plugin' },
    { access: ['other'], left: ['other'], source: computed('accent'), when: 'an installed folder has that name' }
  ])('no notice when $when', async ({ access = ['accent'], left, source, stays }) => {
    saveChoices({ accent: false, kan: true, other: false })
    fileGrants = Object.fromEntries(access.map(id => [id, ['/vault']]))
    savePages(...access)
    folders = { picker: half(source) }

    if (access.includes('other')) {
      folders.other = { marker: { package: 'other' }, source: computed('sample') }
    }

    await withBundled('kan')
    await loader.discoverRuntimePlugins()
    await uninstall('package', stays)

    expect(await notices()).toEqual([])
    expect(Object.keys(fileGrants)).toEqual(left)
    expect(pages()).toEqual(left)
  })
})

describe('what a plugin file exported is forgotten only when its folder is known to be gone', () => {
  const remembered = () => Object.keys(store.diskPluginFolders())

  beforeEach(async () => {
    folders = { alpha: { source: pluginSource('alpha') } }
    await launch()
    expect(remembered()).toEqual([fileOf('alpha')])
  })

  it('after uninstall', async () => {
    await loader.uninstallDiskPlugin('alpha', async () => ({ ok: true }))
    expect(remembered()).toEqual([])
  })

  it('not when the listing failed, a folder in it could not be read, or an installer is replacing it', async () => {
    const readDir = vi.mocked(window.hermesDesktop.readDir)
    const list = readDir.getMockImplementation()!

    readDir.mockImplementation(async () => ({ entries: [], error: 'EIO' }))
    await launch()
    expect(remembered()).toEqual([fileOf('alpha')])

    readDir.mockImplementation(async dir => {
      if (dir !== root) {
        throw new Error('EIO')
      }

      return list(dir)
    })
    await launch()
    expect(remembered()).toEqual([fileOf('alpha')])

    readDir.mockImplementation(list)
    folders = { '.alpha.staging-x1': folders.alpha }
    await launch()
    expect(remembered()).toContain(fileOf('alpha'))
  })

  it('not when it is in another plugins folder', async () => {
    const elsewhere = '/other/.hermes/desktop-plugins/alpha/plugin.js'
    store.rememberDiskPluginFolder(elsewhere, { id: 'other', name: 'other' })
    folders = {}
    await launch()
    expect(remembered()).toEqual([elsewhere])
  })
})

describe('choices are shared by every open window', () => {
  const stored = () => JSON.parse(window.localStorage.getItem(decisionsKey)!)

  /** Version *n* of package half *id*. */
  const put = (id: string, n: number) => {
    folders[id] = { marker: { package: id, version: `${n}` }, source: `${pluginSource(id)}// ${n}` }
  }

  it('saving one choice here keeps the ones made in another window, on and off, across an update', async () => {
    const halves = ['on', 'off', 'fresh']
    folders = { other: { source: pluginSource('other') } }
    halves.forEach(id => put(id, 1))
    saveChoices({ off: true })
    await launch()
    expect([rows().on.status, rows().off.status]).toEqual(['disabled', 'loaded'])

    // The other window turns one half on and one off; this one still has the choices it read at launch.
    saveChoices({ off: false, on: true })
    await store.setPluginEnabled('other', false)
    expect(stored()).toEqual({ off: false, on: true, other: false })

    g.__topLevel = []
    halves.forEach(id => put(id, 2))
    await Promise.all(halves.map(id => saved(fileOf(id))))
    expect([rows().on.status, rows().off.status, rows().fresh.status]).toEqual(['loaded', 'disabled', 'disabled'])
    expect(g.__topLevel).toEqual(['on'])
  })

  it('an update follows a choice another window saved, without this one saving anything', async () => {
    put('off', 1)
    saveChoices({ off: true })
    await launch()

    saveChoices({ off: false })
    window.dispatchEvent(new StorageEvent('storage', { key: decisionsKey }))
    g.__topLevel = []
    put('off', 2)
    await saved(fileOf('off'))
    expect(rows().off.status).toBe('disabled')
    expect(g.__topLevel).toEqual([])
  })

  it('a stale tab cannot turn on again what was turned off here', async () => {
    put('off', 1)
    saveChoices({ off: true })
    await launch()
    await store.setPluginEnabled('off', false)
    store.savePluginChoice('second', false)

    // A tab still running an older version writes the whole copy it read before that.
    saveChoices({ off: true, other: false })
    window.dispatchEvent(new StorageEvent('storage', { key: decisionsKey }))
    store.savePluginChoice('third', true)
    g.__topLevel = []
    put('off', 2)
    await saved(fileOf('off'))
    expect(store.savedPluginChoice('other')).toBe(false)
    expect(store.pluginActive('second')).toBe(false)
    expect(rows().off.status).toBe('disabled')
    expect(g.__topLevel).toEqual([])

    await store.setPluginEnabled('off', true)
    expect(rows().off.status).toBe('loaded')
  })

  /** Another window saves *choices*, and this one hears of it. */
  const savedElsewhere = (choices: Record<string, boolean>) => {
    const oldValue = window.localStorage.getItem(decisionsKey)
    saveChoices(choices)
    window.dispatchEvent(
      new StorageEvent('storage', { key: decisionsKey, newValue: JSON.stringify(choices), oldValue })
    )
  }

  it('follows an "on" from another window after an "off" that was not made here', async () => {
    const halves = ['atLaunch', 'toggled', 'viaPackage']
    halves.forEach(id => put(id, 1))
    saveChoices({ atLaunch: false, toggled: true, viaPackage: false })
    await launch()

    savedElsewhere({ atLaunch: false, toggled: false, viaPackage: false })
    savedElsewhere({ atLaunch: true, toggled: true, viaPackage: true })
    // The package's own switch leaves alone only what is still switched off.
    await store.enablePackageDesktopHalf('viaPackage', { keepUserChoice: true })
    expect(rows().viaPackage.status).toBe('loaded')

    halves.forEach(id => put(id, 2))
    await Promise.all(halves.map(id => saved(fileOf(id))))
    expect(halves.map(id => rows()[id].status)).toEqual(['loaded', 'loaded', 'loaded'])
  })

  it('a choice that storage refused yields to a newer one from another window, and only to that', async () => {
    saveChoices({ kept: false, yields: false })
    await launch()
    const refuse = vi.spyOn(pageStorage(), 'setItem').mockImplementation(() => {
      throw new Error('QuotaExceededError')
    })
    store.savePluginChoice('yields', true)
    store.savePluginChoice('kept', true)
    refuse.mockRestore()

    savedElsewhere({ kept: false, other: true, yields: false })
    expect(store.pluginActive('yields')).toBe(true)
    savedElsewhere({ kept: false, other: true })
    savedElsewhere({ kept: false, other: true, yields: false })
    store.savePluginChoice('third', true)
    expect(stored()).toEqual({ kept: true, other: true, third: true, yields: false })
    expect(store.pluginActive('yields')).toBe(false)
  })

  it('keeps a choice that storage refused when the next one is saved', async () => {
    await launch()
    const refuse = vi.spyOn(pageStorage(), 'setItem').mockImplementation(() => {
      throw new Error('QuotaExceededError')
    })
    store.savePluginChoice('first', false)
    refuse.mockRestore()
    store.savePluginChoice('second', true)
    expect(stored()).toEqual({ first: false, second: true })
  })
})
