// @vitest-environment jsdom
import { afterEach, expect, it } from 'vitest'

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
  publishPlugin({ id: 'probe', kind: 'bundled', name: 'Probe', status: 'disabled' }, { activate: async () => undefined, deactivate: () => undefined })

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

it('keeps a bundled switch storage refused when the next toggle in this window lands', async () => {
  const setItem = Storage.prototype.setItem
  const bundled = 'hermes.desktop.bundledPluginDecisions.v1'

  // The machine map was stored before, and the disk is full from here on.
  window.localStorage.setItem(bundled, JSON.stringify({ kanban: true }))
  Storage.prototype.setItem = function (key: string, value: string) {
    if (key === bundled) {
      throw new DOMException('full', 'QuotaExceededError')
    }

    return setItem.call(this, key, value)
  }

  const handles = { activate: async () => undefined, deactivate: () => undefined }

  try {
    publishPlugin({ id: 'radio', kind: 'bundled', name: 'Radio', status: 'disabled' }, handles)
    publishPlugin({ id: 'probe', kind: 'bundled', name: 'Probe', status: 'disabled' }, handles)

    await setPluginEnabled('radio', false)
    // The second toggle must start from the first one, not from the older stored map.
    await setPluginEnabled('probe', false)

    expect($bundledPluginDecisions.get()).toEqual({ kanban: true, probe: false, radio: false })
  } finally {
    Storage.prototype.setItem = setItem
  }
})
