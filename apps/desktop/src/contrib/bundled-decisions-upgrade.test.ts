// @vitest-environment jsdom
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import { afterEach, expect, it, vi } from 'vitest'

import type { UiPreferencesBridge, UiPreferencesSnapshot } from '@/lib/ui-preferences/sync'
import type * as KanbanApi from '@/plugins/kanban/api'

import type * as PluginsStore from './plugins-store'

// Discovery pulls the disk-door watcher and Kanban's bridge; neither is part of this migration.
vi.mock('@/contrib/runtime-loader', () => ({ watchRuntimePlugins: vi.fn() }))
vi.mock('@/plugins/kanban/api', async () => ({
  ...(await vi.importActual<typeof KanbanApi>('@/plugins/kanban/api')),
  bindApi: () => () => {}
}))

const BUNDLED = 'hermes.desktop.bundledPluginDecisions.v1'
const LOCAL_CHOICES = 'hermes.desktop.pluginDecisions.v2'
const THEME = 'hermes-desktop-theme-v2'

const dirs: string[] = []

function storeFile(): string {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-bundled-migration-'))
  dirs.push(dir)

  return path.join(dir, 'ui-preferences.json')
}

const tick = (ms = 400) => new Promise(resolve => setTimeout(resolve, ms))

afterEach(() => {
  window.localStorage.clear()
  window.sessionStorage.clear()

  for (const dir of dirs.splice(0)) {
    fs.rmSync(dir, { force: true, recursive: true })
  }
})

it('shares an upgrade’s pre-existing bundled switch on boot and survives a snapshot apply', async () => {
  // An upgrade: this origin chose Kanban off before the machine-wide map existed, and the shared
  // key is absent. `entry.ts` captures own keys before the app's module graph evaluates.
  window.localStorage.setItem(LOCAL_CHOICES, JSON.stringify({ kanban: false }))

  vi.resetModules()

  const { readUiPreferences, writeUiPreferences, parseUiPreferencesWrite } = await import(
    '../../electron/ui-preferences'
  )
  const sync = await import('../lib/ui-preferences/sync')

  sync.captureOwnPreferences()

  // Production order: static app imports run discovery before main.tsx starts the sync.
  const { discoverBundledPlugins } = await import('./plugins')
  discoverBundledPlugins()

  const store = await import('./plugins-store')
  expect(store.$bundledPluginDecisions.get()).toEqual({ kanban: false })
  expect(JSON.parse(window.localStorage.getItem(BUNDLED) ?? 'null')).toEqual({ kanban: false })

  const file = storeFile()
  const takeover: { changed: (() => void) | null } = { changed: null }
  const stop = sync.startUiPreferencesSync(
    {
      read: async () => readUiPreferences(file),
      write: payload => writeUiPreferences(file, parseUiPreferencesWrite(payload)),
      onChanged: callback => {
        takeover.changed = () => callback(readUiPreferences(file))

        return () => (takeover.changed = null)
      }
    },
    {
      // main.tsx's boot wiring: publish the migration once the store has answered.
      onSynced: () => store.recordBundledDecisions()
    }
  )

  try {
    await tick()

    // The migrated choice reached the machine's store, not just this origin's cache.
    expect(readUiPreferences(file).values[BUNDLED]).toBe(JSON.stringify({ kanban: false }))
    expect(store.bundledPluginActive('kanban', true)).toBe(false)

    // A later snapshot apply (a peer writes a theme) must not prune the migrated key.
    await writeUiPreferences(file, parseUiPreferencesWrite({ values: { [THEME]: JSON.stringify('light') } }))
    takeover.changed?.()
    await tick(100)

    expect(window.localStorage.getItem(BUNDLED)).toBe(JSON.stringify({ kanban: false }))
    expect(readUiPreferences(file).values[BUNDLED]).toBe(JSON.stringify({ kanban: false }))
    expect(store.$bundledPluginDecisions.get()).toEqual({ kanban: false })
  } finally {
    stop()
  }
})

const JOINED = 'hermes:ui-preferences:generation'

/** Boot an install that already joined this machine's store: `entry.ts` captures its own keys,
 *  the app's modules register plugins, and `main.tsx` starts the sync, publishing the migration
 *  through `onSynced` once the store was read and its snapshot applied. */
interface BootOptions {
  /** Runs after the store read the app uses and before its first write: a peer saving meanwhile. */
  afterRead?: () => Promise<void> | void
  /** A switch the user flips between discovery and the store's first answer. */
  beforeSync?: (plugins: typeof PluginsStore) => Promise<void> | void
  failedReads?: number
  /** The gateway is unreachable: reads answer, writes fail like an offline window's. */
  offlineWrites?: boolean
  snapshot?: UiPreferencesSnapshot
}

async function bootJoinedStore(
  file: string,
  { afterRead, beforeSync, failedReads = 0, offlineWrites = false, snapshot }: BootOptions = {}
) {
  const electron = await import('../../electron/ui-preferences')
  const sync = await import('../lib/ui-preferences/sync')
  const { discoverBundledPlugins } = await import('./plugins')

  window.localStorage.setItem(JOINED, electron.readUiPreferences(file).generation ?? '')
  sync.captureOwnPreferences()

  discoverBundledPlugins()

  const plugins = await import('./plugins-store')

  await beforeSync?.(plugins)

  let failures = failedReads
  const read = async () => {
    if (failures > 0) {
      failures -= 1

      throw new Error('store unreachable')
    }

    const state = electron.readUiPreferences(file)

    await afterRead?.()

    return state
  }

  // Another writer's push, as the native watcher and the Webapp's poll deliver it.
  const pushes: ((state: UiPreferencesSnapshot) => void)[] = []

  const bridge: UiPreferencesBridge = {
    // The host's read of the store, taken before this window's app code loaded.
    ...(snapshot ? { snapshot } : {}),
    read,
    write: offlineWrites
      ? async () => {
          throw new Error('fetch failed')
        }
      : payload => electron.writeUiPreferences(file, electron.parseUiPreferencesWrite(payload)),
    onChanged: callback => {
      pushes.push(callback)

      return () => void pushes.splice(pushes.indexOf(callback), 1)
    }
  }

  const stop = sync.startUiPreferencesSync(bridge, { onSynced: () => plugins.recordBundledDecisions() })

  return { push: () => pushes.forEach(callback => callback(electron.readUiPreferences(file))), stop, store: plugins }
}

it('migrates a pre-existing switch onto an already-joined machine with a theme-only file', async () => {
  // Upgrade: this origin chose Kanban off before the shared map existed, and the store it joined
  // long ago holds a theme but no bundled key. A snapshot apply prunes the seeded map.
  window.localStorage.setItem(LOCAL_CHOICES, JSON.stringify({ kanban: false }))

  vi.resetModules()

  const electron = await import('../../electron/ui-preferences')
  const file = storeFile()

  await electron.writeUiPreferences(
    file,
    electron.parseUiPreferencesWrite({ values: { [THEME]: JSON.stringify('dark') } })
  )

  const { store, stop } = await bootJoinedStore(file)

  try {
    await tick()

    const { values } = electron.readUiPreferences(file)

    expect(values[BUNDLED]).toBe(JSON.stringify({ kanban: false }))
    // The rest of the machine's preferences are untouched.
    expect(values[THEME]).toBe(JSON.stringify('dark'))
    expect(JSON.parse(window.localStorage.getItem(BUNDLED) ?? 'null')).toEqual({ kanban: false })
    expect(store.bundledPluginActive('kanban', true)).toBe(false)
  } finally {
    stop()
  }
})

it('adds the old local switch beside a machine map that already answers another bundled id', async () => {
  // Bot Mode was turned on in another origin; this one disabled it locally before the shared map
  // existed, along with Kanban. The machine's Bot Mode must win, and Kanban must still migrate.
  window.localStorage.setItem(LOCAL_CHOICES, JSON.stringify({ 'hermes-bots': false, kanban: false }))

  vi.resetModules()

  const electron = await import('../../electron/ui-preferences')
  const file = storeFile()

  await electron.writeUiPreferences(
    file,
    electron.parseUiPreferencesWrite({
      values: { [BUNDLED]: JSON.stringify({ 'hermes-bots': true }), [THEME]: JSON.stringify('dark') }
    })
  )

  const { store, stop } = await bootJoinedStore(file)

  try {
    await tick()

    const { values } = electron.readUiPreferences(file)

    expect(JSON.parse(values[BUNDLED] ?? 'null')).toEqual({ 'hermes-bots': true, kanban: false })
    expect(values[THEME]).toBe(JSON.stringify('dark'))
    expect(store.bundledPluginActive('hermes-bots', false)).toBe(true)
    expect(store.bundledPluginActive('kanban', true)).toBe(false)
  } finally {
    stop()
  }
})

it('keeps a switch a peer saves while this app loads, publishing only the id the machine lacks', async () => {
  // Upgrade: this origin chose Kanban on and Radio off before the shared map existed, and the
  // machine's store holds a theme but no bundled key.
  window.localStorage.setItem(LOCAL_CHOICES, JSON.stringify({ kanban: true, radio: false }))

  vi.resetModules()

  const electron = await import('../../electron/ui-preferences')
  const file = path.join(fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-bundled-peer-')), 'ui-preferences.json')

  dirs.push(path.dirname(file))

  await electron.writeUiPreferences(
    file,
    electron.parseUiPreferencesWrite({ values: { [THEME]: JSON.stringify('dark') } })
  )

  // The host read the store before this window loaded; a peer turns Kanban off after that.
  const preload = electron.readUiPreferences(file)
  await electron.writeUiPreferences(
    file,
    electron.parseUiPreferencesWrite({ values: { [BUNDLED]: JSON.stringify({ kanban: false }) } })
  )

  const { store, stop } = await bootJoinedStore(file, { snapshot: preload })

  try {
    await tick()

    const { values } = electron.readUiPreferences(file)

    // The peer's newer off stands; only the id the machine had no answer for is filled in.
    expect(JSON.parse(values[BUNDLED] ?? 'null')).toEqual({ kanban: false, radio: false })
    expect(values[THEME]).toBe(JSON.stringify('dark'))
    expect(store.bundledPluginActive('kanban', true)).toBe(false)
    expect(store.bundledPluginActive('radio', false)).toBe(false)
  } finally {
    stop()
  }
})

it('follows a peer’s switch on the only migrated id instead of publishing it back', async () => {
  // Kanban is the one bundled id this origin chose before the shared map existed.
  window.localStorage.setItem(LOCAL_CHOICES, JSON.stringify({ kanban: true }))

  vi.resetModules()

  const electron = await import('../../electron/ui-preferences')
  const file = storeFile()

  await electron.writeUiPreferences(
    file,
    electron.parseUiPreferencesWrite({ values: { [THEME]: JSON.stringify('dark') } })
  )

  // The host read the store before this window loaded; a peer turns Kanban off after that.
  const preload = electron.readUiPreferences(file)
  await electron.writeUiPreferences(
    file,
    electron.parseUiPreferencesWrite({ values: { [BUNDLED]: JSON.stringify({ kanban: false }) } })
  )

  const { store, stop } = await bootJoinedStore(file, { snapshot: preload })

  try {
    await tick()

    // This window follows the peer: it turns Kanban off here too, and its older choice never
    // reaches the store.
    expect(JSON.parse(electron.readUiPreferences(file).values[BUNDLED] ?? 'null')).toEqual({ kanban: false })
    expect(store.$bundledPluginDecisions.get()).toEqual({ kanban: false })
    expect(store.bundledPluginActive('kanban', true)).toBe(false)
  } finally {
    stop()
  }
})

it('publishes nothing while the store cannot be read, then adopts it when it answers', async () => {
  window.localStorage.setItem(LOCAL_CHOICES, JSON.stringify({ kanban: true, radio: false }))

  vi.resetModules()

  const electron = await import('../../electron/ui-preferences')
  const file = storeFile()

  await electron.writeUiPreferences(
    file,
    electron.parseUiPreferencesWrite({ values: { [THEME]: JSON.stringify('dark') } })
  )

  const preload = electron.readUiPreferences(file)
  await electron.writeUiPreferences(
    file,
    electron.parseUiPreferencesWrite({ values: { [BUNDLED]: JSON.stringify({ kanban: false }) } })
  )

  // The store is unreachable for the read the boot makes before publishing.
  const { store, stop } = await bootJoinedStore(file, { failedReads: 1, snapshot: preload })

  try {
    await tick()

    // Nothing was published from this origin's older choice: the peer's answer is untouched.
    expect(JSON.parse(electron.readUiPreferences(file).values[BUNDLED] ?? 'null')).toEqual({ kanban: false })

    // The retry reads the store, applies it, and publishes only the id it has no answer for.
    await tick(6000)

    expect(JSON.parse(electron.readUiPreferences(file).values[BUNDLED] ?? 'null')).toEqual({
      kanban: false,
      radio: false
    })
    expect(store.bundledPluginActive('kanban', true)).toBe(false)
    expect(store.bundledPluginActive('radio', true)).toBe(false)
  } finally {
    stop()
  }
})

it('republishes a switch flipped before the store answered, over a failed first read', async () => {
  // Kanban migrates from this origin's pre-shared choice; Radio is flipped while the store is
  // still unreachable, so the machine's later answer must not drop it.
  window.localStorage.setItem(LOCAL_CHOICES, JSON.stringify({ kanban: true }))

  vi.resetModules()

  const electron = await import('../../electron/ui-preferences')
  const file = storeFile()

  await electron.writeUiPreferences(
    file,
    electron.parseUiPreferencesWrite({ values: { [THEME]: JSON.stringify('dark') } })
  )

  const preload = electron.readUiPreferences(file)
  const { store, stop } = await bootJoinedStore(file, {
    beforeSync: async plugins => plugins.setPluginEnabled('radio', false),
    failedReads: 1,
    snapshot: preload
  })

  try {
    // The first read fails; the retry answers and the migration publishes both switches.
    await tick(6000)

    const { values } = electron.readUiPreferences(file)

    expect(JSON.parse(values[BUNDLED] ?? 'null')).toEqual({ kanban: true, radio: false })
    expect(store.bundledPluginActive('kanban', false)).toBe(true)
    expect(store.bundledPluginActive('radio', true)).toBe(false)
  } finally {
    stop()
  }
})

/** Another window turns Kanban off in the machine's store. */
const peerTurnsKanbanOff = (file: string) => async () => {
  const electron = await import('../../electron/ui-preferences')

  await electron.writeUiPreferences(
    file,
    electron.parseUiPreferencesWrite({ values: { [BUNDLED]: JSON.stringify({ kanban: false }) } })
  )
}

it('lets a peer’s answer pushed before the flush win over a migrated switch', async () => {
  // This origin chose Kanban and Radio on before the machine-wide map existed.
  window.localStorage.setItem(LOCAL_CHOICES, JSON.stringify({ kanban: true, radio: true }))

  vi.resetModules()

  const electron = await import('../../electron/ui-preferences')
  const file = storeFile()

  await electron.writeUiPreferences(
    file,
    electron.parseUiPreferencesWrite({ values: { [THEME]: JSON.stringify('dark') } })
  )

  const preload = electron.readUiPreferences(file)
  const { push, stop, store } = await bootJoinedStore(file, { afterRead: peerTurnsKanbanOff(file), snapshot: preload })

  try {
    // The migration is pending and the flush has not run when the other window's answer is pushed.
    await tick(30)
    push()
    await tick()

    expect(JSON.parse(electron.readUiPreferences(file).values[BUNDLED] ?? 'null')).toEqual({
      kanban: false,
      radio: true
    })
    expect(store.$bundledPluginDecisions.get()).toEqual({ kanban: false, radio: true })
  } finally {
    stop()
  }
})

it('keeps a migrated switch fill-only when a user toggle joins the same batch', async () => {
  window.localStorage.setItem(LOCAL_CHOICES, JSON.stringify({ kanban: true, radio: true }))

  vi.resetModules()

  const electron = await import('../../electron/ui-preferences')
  const file = storeFile()

  await electron.writeUiPreferences(
    file,
    electron.parseUiPreferencesWrite({ values: { [THEME]: JSON.stringify('dark') } })
  )

  const preload = electron.readUiPreferences(file)
  const { stop, store } = await bootJoinedStore(file, { afterRead: peerTurnsKanbanOff(file), snapshot: preload })

  try {
    // The migration is pending; the user turns Radio off before the flush goes out.
    await tick(30)
    await store.setPluginEnabled('radio', false)
    await tick()

    // Kanban stays fill-only (the peer's off wins), and Radio carries this window's choice.
    expect(JSON.parse(electron.readUiPreferences(file).values[BUNDLED] ?? 'null')).toEqual({
      kanban: false,
      radio: false
    })
  } finally {
    stop()
  }
})

it('keeps a queued migration fill-only across a reload', async () => {
  window.localStorage.setItem(LOCAL_CHOICES, JSON.stringify({ kanban: true, radio: true }))

  vi.resetModules()

  const electron = await import('../../electron/ui-preferences')
  const file = storeFile()

  await electron.writeUiPreferences(
    file,
    electron.parseUiPreferencesWrite({ values: { [THEME]: JSON.stringify('dark') } })
  )

  const preload = electron.readUiPreferences(file)
  const first = await bootJoinedStore(file, { offlineWrites: true, snapshot: preload })
  await tick()

  // The window closes with the migration still unsent; the next load must still fill only.
  window.dispatchEvent(new PageTransitionEvent('pagehide'))
  Object.defineProperty(document, 'visibilityState', { configurable: true, get: () => 'hidden' })
  document.dispatchEvent(new Event('visibilitychange'))
  Reflect.deleteProperty(document, 'visibilityState')
  first.stop()
  window.sessionStorage.clear()

  // Another window turns Kanban off meanwhile.
  await peerTurnsKanbanOff(file)()

  vi.resetModules()
  const second = await bootJoinedStore(file, { snapshot: electron.readUiPreferences(file) })

  try {
    await tick()

    expect(JSON.parse(electron.readUiPreferences(file).values[BUNDLED] ?? 'null')).toEqual({
      kanban: false,
      radio: true
    })
  } finally {
    second.stop()
  }
})
