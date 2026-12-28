import { describe, expect, it } from 'vitest'

import type { AgentPluginRow } from '@/store/agent-plugins'

import {
  pluginSettingsEntries,
  type PluginSettingsPage,
  resolvePluginSettingsTarget,
  settingsPageContribution
} from './settings-pages'

const render = () => null
const child = { id: 'advanced', render, title: 'Advanced' }
const agent: AgentPluginRow = {
  description: '',
  key: 'voice_gate',
  name: 'voice_gate',
  settings_schema: [{ description: '', key: 'device', label: 'Device', required: false, type: 'string' }],
  source: 'user',
  status: 'enabled',
  version: '1.0.0'
}

function entriesFor(hideAgentSettings: unknown, packageName = 'voice_gate', pluginId = 'voice') {
  const page = { children: [child], hideAgentSettings, id: 'main', render, title: 'Voice' } as PluginSettingsPage

  return pluginSettingsEntries({
    configTitle: 'Agent settings',
    contributions: [{ ...settingsPageContribution(page), id: `${pluginId}:main`, source: `plugin:${pluginId}` }],
    packageOf: () => packageName,
    rows: [agent, { ...agent, key: 'other', name: 'other' }]
  })
}

describe('unified plugin settings', () => {
  it('keeps custom pages and sends the agent gear to the replacement form', () => {
    const entries = entriesFor(true)
    const entry = entries.find(item => item.pluginId === 'voice')

    expect(entry?.children).toEqual([child])
    expect(resolvePluginSettingsTarget(entries, { agent: 'voice_gate' })).toEqual({ entry })
    expect(resolvePluginSettingsTarget(entries, { plugin: 'voice', page: 'advanced' })).toEqual({ child, entry })
    expect(resolvePluginSettingsTarget(entries, { agent: 'other' })?.entry.kind).toBe('agent')
  })

  it('does not hide a different package’s schema on a plugin id collision', () => {
    const entries = entriesFor(true, 'unrelated', 'voice_gate')

    expect(resolvePluginSettingsTarget(entries, { agent: 'voice_gate' })?.child?.agentKey).toBe('voice_gate')
  })

  it.each([undefined, false, 'true', 1])('keeps the schema form for %s', value => {
    const target = resolvePluginSettingsTarget(entriesFor(value), { agent: 'voice_gate' })

    expect(target?.child?.agentKey).toBe('voice_gate')
  })
})
