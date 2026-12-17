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
  $pluginDecisions.set({})
  $bundledPluginDecisions.set({})
  dropPlugin('probe')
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

it('rebuilds a seed an applied snapshot pruned, keeping the machine’s answer', () => {
  $pluginDecisions.set({ 'hermes-bots': false, kanban: false })

  seedBundledDecisions(['hermes-bots', 'kanban'])
  expect($bundledPluginDecisions.get()).toEqual({ 'hermes-bots': false, kanban: false })

  // A joined snapshot carries Bot Mode on; applying it prunes the ids the store lacks.
  $bundledPluginDecisions.set({ 'hermes-bots': true })
  recordBundledDecisions()

  // The machine's Bot Mode survives, and the old local Kanban choice is back in the map.
  expect($bundledPluginDecisions.get()).toEqual({ 'hermes-bots': true, kanban: false })

  // A map the machine already answers in full is left alone.
  $bundledPluginDecisions.set({ 'hermes-bots': true, kanban: true })
  recordBundledDecisions()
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
