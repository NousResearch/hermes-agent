// @vitest-environment jsdom
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import { afterEach, expect, it, vi } from 'vitest'

import type * as KanbanApi from '@/plugins/kanban/api'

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
