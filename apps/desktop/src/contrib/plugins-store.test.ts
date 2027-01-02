// @vitest-environment jsdom
import { afterEach, expect, it, vi } from 'vitest'

import { isSharedPreferenceKey } from '@/lib/ui-preferences/keys'

import {
  $bundledPluginDecisions,
  $effectivePluginDecisions,
  $pluginDecisions,
  bundledPluginActive,
  dropPlugin,
  pluginActive,
  publishPlugin,
  recordBundledDecisions,
  seedBundledDecisions,
  setPluginEnabled
} from './plugins-store'

afterEach(() => {
  window.localStorage.clear()
  $pluginDecisions.set({})
  $bundledPluginDecisions.set({})
  dropPlugin('probe')
  dropPlugin('radio')
  dropPlugin('installed')
})

it('shares the switch of a bundled plugin with the machine while installed plugins stay per origin', () => {
  // App code shipped in both renderers: one answer for the desktop app and its Webapp.
  expect(isSharedPreferenceKey('hermes.desktop.bundledPluginDecisions.v1')).toBe(true)
  // Installed plugins are a grant; their decision must not leave this origin.
  expect(isSharedPreferenceKey('hermes.desktop.pluginDecisions.v2')).toBe(false)
})

it('lets the machine-wide choice win over a stale per-origin one, then falls back to it', () => {
  $pluginDecisions.set({ probe: false })
  $bundledPluginDecisions.set({ probe: true })
  expect(bundledPluginActive('probe', false)).toBe(true)

  $bundledPluginDecisions.set({})
  expect(bundledPluginActive('probe', false)).toBe(false)

  $pluginDecisions.set({})
  expect(bundledPluginActive('probe', false)).toBe(false)
  expect(bundledPluginActive('probe')).toBe(true)
  expect(pluginActive('probe', false)).toBe(false)
})

it('adopts pre-existing per-origin bundled choices into the machine map without overwriting one', () => {
  $pluginDecisions.set({ probe: true, installed: true })

  seedBundledDecisions(['probe'])

  // Only the bundled id is adopted; an installed plugin's decision stays local.
  expect($bundledPluginDecisions.get()).toEqual({ probe: true })

  $bundledPluginDecisions.set({ probe: false })
  seedBundledDecisions(['probe'])
  expect($bundledPluginDecisions.get().probe).toBe(false)
})

it('re-publishes a seed an applied snapshot pruned, keeping the machine’s answer', async () => {
  $pluginDecisions.set({ 'hermes-bots': false, kanban: false })

  seedBundledDecisions(['hermes-bots', 'kanban'])
  expect($bundledPluginDecisions.get()).toEqual({ 'hermes-bots': false, kanban: false })

  // A joined snapshot carries Bot Mode on; applying it prunes the ids the store lacks.
  $bundledPluginDecisions.set({ 'hermes-bots': true })
  await recordBundledDecisions()

  // The machine's Bot Mode survives, and the old local Kanban choice is back in the map.
  expect($bundledPluginDecisions.get()).toEqual({ 'hermes-bots': true, kanban: false })

  // A map the machine already answers in full is left alone.
  $bundledPluginDecisions.set({ 'hermes-bots': true, kanban: true })
  await recordBundledDecisions()
  expect($bundledPluginDecisions.get()).toEqual({ 'hermes-bots': true, kanban: true })
})

it('gives SDK readers one effective view, with the machine switch winning for a bundled id', () => {
  publishPlugin({ id: 'probe', kind: 'bundled', name: 'Probe', status: 'loaded' })
  $pluginDecisions.set({ installed: false, probe: false })
  $bundledPluginDecisions.set({ probe: true })

  expect($effectivePluginDecisions.get()).toEqual({ installed: false, probe: true })
})

it('writes a bundled toggle to the machine map and keeps the per-origin record in step', async () => {
  const activate = async () => undefined
  const deactivate = () => undefined
  publishPlugin({ id: 'probe', kind: 'bundled', name: 'Probe', status: 'disabled' }, { activate, deactivate })

  await setPluginEnabled('probe', true)
  expect($bundledPluginDecisions.get().probe).toBe(true)
  expect($pluginDecisions.get().probe).toBe(true)

  await setPluginEnabled('probe', false)
  expect($bundledPluginDecisions.get().probe).toBe(false)
  expect($pluginDecisions.get().probe).toBe(false)
})

it('keeps an installed plugin’s newer off when a bundled toggle mirrors into this origin', async () => {
  // Another window turned an installed plugin off and wrote it whole; its storage event has not
  // reached this one, so this window's copy of the per-origin record is still the older one.
  window.localStorage.setItem('hermes.desktop.pluginDecisions.v2', JSON.stringify({ installed: false }))
  publishPlugin(
    { id: 'probe', kind: 'bundled', name: 'Probe', status: 'disabled' },
    { activate: async () => undefined, deactivate: () => undefined }
  )

  await setPluginEnabled('probe', true)

  // The mirror keeps the installed plugin's own answer: a stale whole-map write would have dropped
  // it, and the plugin would come back on at the next launch.
  expect(JSON.parse(window.localStorage.getItem('hermes.desktop.pluginDecisions.v2') ?? 'null')).toEqual({
    installed: false,
    probe: true
  })
  expect($pluginDecisions.get().installed).toBe(false)
  expect($bundledPluginDecisions.get().probe).toBe(true)
})

/** Make this origin's storage refuse writes to *key* (a full disk) until the returned restore runs. */
function refuseStorageFor(key: string): () => void {
  const storage = window.localStorage
  const setItem = storage.setItem

  storage.setItem = (name: string, value: string) => {
    if (name === key) {
      throw new DOMException('full', 'QuotaExceededError')
    }

    setItem.call(storage, name, value)
  }

  return () => {
    storage.setItem = setItem
  }
}

it('marks the migrated switches fill-only, even when there is no snapshot to apply', async () => {
  // A fresh module graph: the migration state belongs to one boot.
  vi.resetModules()

  const { onPersistenceEvent } = await import('@/lib/storage')
  const store = await import('./plugins-store')
  const marks: string[][] = []
  const stop = onPersistenceEvent(event => {
    if (event.fillFields) {
      marks.push(event.fillFields)
    }
  })

  try {
    store.$pluginDecisions.set({ kanban: true, radio: true })
    store.seedBundledDecisions(['kanban', 'radio'])

    // A machine store with nothing to apply (its first launch) leaves the seeded map in place.
    store.recordBundledDecisions()

    expect(marks.at(-1)).toEqual(['kanban', 'radio'])
  } finally {
    stop()
  }
})

it('keeps a switch the user flipped before the store answered out of the fill-only set', async () => {
  vi.resetModules()

  const { onPersistenceEvent } = await import('@/lib/storage')
  const store = await import('./plugins-store')
  const handles = { activate: async () => undefined, deactivate: () => undefined }
  const marks: string[][] = []
  const stop = onPersistenceEvent(event => {
    if (event.fillFields) {
      marks.push(event.fillFields)
    }
  })

  try {
    store.$pluginDecisions.set({ kanban: true, radio: true })
    store.seedBundledDecisions(['kanban', 'radio'])
    store.publishPlugin({ id: 'radio', kind: 'bundled', name: 'Radio', status: 'disabled' }, handles)

    // The user turns Radio off before the store's first answer: that is a choice, not a migration.
    await store.setPluginEnabled('radio', false)
    store.recordBundledDecisions()

    expect(marks.at(-1)).toEqual(['kanban'])
  } finally {
    stop()
  }
})

it('keeps a bundled switch storage refused when the next toggle in this window lands', async () => {
  const bundled = 'hermes.desktop.bundledPluginDecisions.v1'
  const handles = { activate: async () => undefined, deactivate: () => undefined }

  // The machine map was stored before, and the disk is full from here on.
  window.localStorage.setItem(bundled, JSON.stringify({ kanban: true }))
  const restore = refuseStorageFor(bundled)

  try {
    publishPlugin({ id: 'radio', kind: 'bundled', name: 'Radio', status: 'disabled' }, handles)
    publishPlugin({ id: 'probe', kind: 'bundled', name: 'Probe', status: 'disabled' }, handles)

    await setPluginEnabled('radio', false)
    // The second toggle must start from the first one, not from the older stored map.
    await setPluginEnabled('probe', false)

    expect($bundledPluginDecisions.get()).toEqual({ kanban: true, probe: false, radio: false })
  } finally {
    restore()
    // One write storage takes clears what it refused, so nothing leaks into the next test.
    await setPluginEnabled('probe', false)
  }
})

it('lets another window’s newer switch win over one this window could not store', async () => {
  const bundled = 'hermes.desktop.bundledPluginDecisions.v1'
  const handles = { activate: async () => undefined, deactivate: async () => undefined }
  const restore = refuseStorageFor(bundled)

  publishPlugin({ id: 'probe', kind: 'bundled', name: 'Probe', status: 'disabled' }, handles)
  publishPlugin({ id: 'radio', kind: 'bundled', name: 'Radio', status: 'disabled' }, handles)

  try {
    // This window turns Probe off and storage refuses it.
    await setPluginEnabled('probe', false)
    expect($bundledPluginDecisions.get()).toEqual({ probe: false })
  } finally {
    restore()
  }

  // Another window answers Probe on: its write lands in shared storage, and its `storage` event
  // updates this window's copy (`persisted.ts`'s listener).
  window.localStorage.setItem(bundled, JSON.stringify({ probe: true }))
  $bundledPluginDecisions.set({ probe: true })

  // A later toggle here must not revive the refused `probe: false` over that answer.
  await setPluginEnabled('radio', false)

  expect($bundledPluginDecisions.get()).toEqual({ probe: true, radio: false })
})

it('keeps a switch another window stored before its storage event arrives', async () => {
  const bundled = 'hermes.desktop.bundledPluginDecisions.v1'
  const handles = { activate: async () => undefined, deactivate: async () => undefined }

  publishPlugin({ id: 'radio', kind: 'bundled', name: 'Radio', status: 'disabled' }, handles)

  // This window's copy still says Kanban is on; another window has already stored it off, and its
  // `storage` event has not reached this one yet.
  $bundledPluginDecisions.set({ kanban: true })
  window.localStorage.setItem(bundled, JSON.stringify({ kanban: false }))

  await setPluginEnabled('radio', false)

  // The stored answer outranks the older cached copy, and this window's toggle joins it.
  expect(JSON.parse(window.localStorage.getItem(bundled) ?? 'null')).toEqual({ kanban: false, radio: false })
  expect($bundledPluginDecisions.get()).toEqual({ kanban: false, radio: false })
})
