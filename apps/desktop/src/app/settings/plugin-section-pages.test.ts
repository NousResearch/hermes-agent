import { describe, expect, it } from 'vitest'

import { pluginSettingsEntries, SETTINGS_PLUGINS_AREA } from '@/contrib/settings-pages'
import type { Contribution } from '@/contrib/types'

import { pluginPagesInSection, pluginSectionPageId, pluginsRailEntries } from './plugin-settings'
import { resolveSettingsSubpage } from './subpages'

const render = () => null

const page = (id: string, title: string, section?: string): Contribution => ({
  area: SETTINGS_PLUGINS_AREA,
  data: { section },
  id,
  render,
  source: `plugin:${id.split(':')[0]}`,
  title
})

// The views Settings lets a plugin page file itself under (those with sub-pages).
const SECTIONS = ['config:memory', 'sessions'] as const

const entries = pluginSettingsEntries({
  configTitle: 'Agent settings',
  contributions: [
    page('importer:main', 'Importer', 'memory'),
    page('archive:main', 'Archive tools', 'sessions'),
    page('weather:main', 'Weather'),
    page('lost:main', 'Lost', 'billing')
  ],
  rows: [
    {
      description: '',
      key: 'notes',
      name: 'notes',
      settings_schema: [{ description: '', key: 'region', label: 'Region', required: false, type: 'string' }],
      source: 'user',
      status: 'enabled',
      version: '1.0.0'
    }
  ]
})

describe('plugin pages filed under a core Settings section', () => {
  it('list under the section they name, by config section id or view id', () => {
    expect(pluginPagesInSection(entries, 'config:memory', SECTIONS).map(entry => entry.title)).toEqual(['Importer'])
    expect(pluginPagesInSection(entries, 'sessions', SECTIONS).map(entry => entry.title)).toEqual(['Archive tools'])
  })

  it('leave Settings ▸ Plugins, which keeps every other page', () => {
    expect(pluginsRailEntries(entries, SECTIONS).map(entry => entry.title)).toEqual(['Lost', 'notes', 'Weather'])
  })

  it('resolve as a sub-page of their section, without displacing its first page', () => {
    const id = pluginSectionPageId(pluginPagesInSection(entries, 'config:memory', SECTIONS)[0]!)
    const at = (page: string) => new URLSearchParams({ page })

    expect(resolveSettingsSubpage('config:memory', at(id), [id])).toBe(id)
    expect(resolveSettingsSubpage('config:memory', at('persistent'), [id])).toBe('persistent')
    // A plugin page that is gone (disabled, uninstalled) lands on the section's first page.
    expect(resolveSettingsSubpage('config:memory', at(id), [])).toBe('persistent')
    expect(resolveSettingsSubpage('config:memory', new URLSearchParams(), [id])).toBe('persistent')
  })
})
