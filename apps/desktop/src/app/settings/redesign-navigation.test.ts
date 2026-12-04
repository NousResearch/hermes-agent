import { expect, it } from 'vitest'

import { TRANSLATIONS } from '@/i18n'

import { SECTIONS } from './constants'
import {
  REDESIGN_SETTINGS_SECTIONS,
  redesignSettingsLabels,
  redesignSettingsNavigation
} from './redesign-navigation'
import { redesignNavigationCopy } from './redesign-navigation-copy'

const copy = redesignNavigationCopy('en')
const labels = redesignSettingsLabels(TRANSLATIONS.en, copy)

it('orders Usage after Account & Plan and System before About & Updates', () => {
  expect(REDESIGN_SETTINGS_SECTIONS.indexOf('usage')).toBe(REDESIGN_SETTINGS_SECTIONS.indexOf('billing') + 1)
  expect(REDESIGN_SETTINGS_SECTIONS.indexOf('system')).toBe(REDESIGN_SETTINGS_SECTIONS.indexOf('about') - 1)
  expect(labels.usage).toBe(TRANSLATIONS.en.commandCenter.sections.usage)
  expect(labels.system).toBe(TRANSLATIONS.en.commandCenter.sections.system)
})

it('keeps every destination the redesign already showed, plus Providers & Keys under Advanced', () => {
  const groups = [
    ...SECTIONS.map(section => ({
      active: false,
      children: undefined,
      icon: section.icon,
      id: `config:${section.id}`,
      label: section.label,
      onSelect: () => {}
    })),
    ...['billing', 'providers', 'gateway', 'keybinds', 'notifications', 'sessions', 'plugins', 'about', 'usage', 'system'].map(
      id => ({ active: false, children: undefined, icon: SECTIONS[0].icon, id, label: id, onSelect: () => {} })
    )
  ]

  const ordered = redesignSettingsNavigation(groups, labels).map(group => group.id)

  expect(ordered.slice(0, 4)).toEqual(['billing', 'usage', 'config:appearance', 'notifications'])
  expect(ordered).toContain('sessions')
  expect(ordered).toContain('system')
  expect(ordered.at(-1)).toBe('config:advanced')
  expect(ordered.indexOf('system')).toBeLessThan(ordered.indexOf('about'))

  const advanced = redesignSettingsNavigation(groups, labels).at(-1)
  const advancedIds = advanced?.children?.map(child => child.id) ?? []

  expect(advancedIds).toContain('providers')
  expect(advancedIds).toContain('plugins')
})

it('keeps Providers and Tools & Keys as top-level pages, with no breadcrumb', () => {
  const accounts = group('pview:accounts', undefined, true)
  const tools = group('kview:tools', undefined, true)
  const providers = group('providers', [accounts], true)
  const keys = group('keys', [tools], true)
  const source = [providers, keys, group('config:advanced')]

  const providerPage = settingsNavigationPresentation(source, true, 'providers', 'accounts')
  expect(providerPage.headerGroup?.label).toBe('providers')
  expect(providerPage.headerChild).toBeUndefined()

  const keysPage = settingsNavigationPresentation(
    [group('providers'), group('keys', [tools], true), group('config:advanced')],
    true,
    'keys',
    'tools'
  )
  expect(keysPage.headerGroup?.label).toBe('keys')
  expect(keysPage.headerChild).toBeUndefined()

  // A Settings subpage keeps its trail: Settings › Section › Page.
  const main = group('config:model:main', undefined, true)
  const model = group('config:model', [main], true)
  const subpage = settingsNavigationPresentation([model, group('config:advanced')], true, 'config:model', 'main')
  expect(subpage.headerGroup?.label).toBe('config:model')
  expect(subpage.headerChild?.label).toBe('config:model:main')
})

it('draws Advanced as one page under Advanced, with no breadcrumb on any of its tabs', () => {
  const runtime = group('config:advanced:runtime', undefined, true)
  const advanced = group('config:advanced', [runtime], true)

  const page = settingsNavigationPresentation([advanced], true, 'config:advanced', 'runtime')
  expect(page.headerGroup?.label).toBe('config:advanced')
  expect(page.headerChild).toBeUndefined()
})
