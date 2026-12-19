import { expect, it } from 'vitest'

import { TRANSLATIONS } from '@/i18n'
import { normalizeSearchQuery, scoreSearchDocument } from '@/lib/search-match'

import { redesignSettingsLabels } from '../settings/redesign-navigation'
import { redesignNavigationCopy } from '../settings/redesign-navigation-copy'

import { type SettingsDestinationItem, settingsDestinationItems } from './settings-destinations'

const copy = redesignNavigationCopy('en')
const rail = redesignSettingsLabels(TRANSLATIONS.en, copy)

const gatewayKeywords = (portal: boolean) => [
  ...(portal ? [] : ['connection', 'connections']),
  'messaging',
  'remote',
  'multi',
  'instances',
  'ssh',
  'cloud',
  'add gateway',
  'machine',
  'machines',
  'add machine',
  'registry'
]

const items = (portal: boolean) =>
  settingsDestinationItems({
    copy,
    gatewayKeywords: gatewayKeywords(portal),
    idPrefix: 'set',
    portal,
    t: TRANSLATIONS.en
  })

const matches = (row: SettingsDestinationItem, query: string) =>
  scoreSearchDocument(row, normalizeSearchQuery(query)) > 0

const topTab = (portal: boolean, query: string): string | undefined =>
  items(portal)
    .map(row => ({ row, score: scoreSearchDocument(row, normalizeSearchQuery(query)) }))
    .filter(entry => entry.score > 0)
    .sort((a, b) => b.score - a.score)[0]?.row.tab

it('names Settings destinations as the redesign rail does, with classic names still searchable', () => {
  const rows = items(true)

  const billing = rows.find(row => row.tab === 'billing')!
  const sessions = rows.find(row => row.tab === 'sessions')!
  const gateway = rows.find(row => row.tab === 'gateway')!
  const about = rows.find(row => row.tab === 'about')!

  expect([billing.label, sessions.label, gateway.label, about.label]).toEqual([
    'Account & Plan',
    'Chats & History',
    'Machines',
    'About & Updates'
  ])
  expect([billing.label, sessions.label, gateway.label, about.label]).toEqual([
    rail.billing,
    rail.sessions,
    rail.gateway,
    rail.about
  ])

  expect(matches(billing, 'Account & Plan')).toBe(true)
  expect(matches(sessions, 'Chats & History')).toBe(true)
  expect(matches(gateway, 'Machines')).toBe(true)

  // The classic names survive as search terms in the redesign.
  expect(billing.keywords).toContain(TRANSLATIONS.en.settings.nav.billing)
  expect(sessions.keywords).toContain(TRANSLATIONS.en.settings.nav.archivedChats)
  expect(gateway.keywords).toContain(TRANSLATIONS.en.settings.nav.gateway)
  expect(matches(sessions, 'Archived Chats')).toBe(true)
  expect(matches(gateway, 'Gateways')).toBe(true)
})

it('keeps classic’s destination names and search terms unchanged', () => {
  const rows = items(false)

  expect(rows.find(row => row.tab === 'billing')!.label).toBe(TRANSLATIONS.en.settings.nav.billing)
  expect(rows.find(row => row.tab === 'sessions')!.label).toBe(TRANSLATIONS.en.settings.nav.archivedChats)
  expect(rows.find(row => row.tab === 'gateway')!.label).toBe(TRANSLATIONS.en.settings.nav.gateway)
  expect(rows.find(row => row.tab === 'about')!.label).toBe(TRANSLATIONS.en.settings.nav.about)
  expect(matches(rows.find(row => row.tab === 'gateway')!, 'Machines')).toBe(true)
})

it('lists every config section and standalone destination once', () => {
  const rows = items(true)
  const ids = rows.map(row => row.id)

  expect(new Set(ids).size).toBe(ids.length)
  expect(ids).toContain('set-config-appearance')
  expect(ids).toContain('set-billing')
  expect(ids).toContain('set-sessions')
  expect(ids).toContain('set-gateway')
})

it('adds Usage and System to the redesign search with the moved Command Center terms', () => {
  const rows = items(true)
  const usage = rows.find(row => row.tab === 'usage')!
  const system = rows.find(row => row.tab === 'system')!

  expect([usage.label, usage.id]).toEqual(['Usage', 'set-usage'])
  expect([usage.label, usage.id]).toEqual([rail.usage, 'set-usage'])
  expect(usage.label).toBe('Usage')
  expect(system.label).toBe('System')
  expect(matches(usage, 'command center')).toBe(true)
  expect(matches(usage, 'tokens')).toBe(true)
  expect(matches(system, 'command center')).toBe(true)
  expect(matches(system, 'logs')).toBe(true)
  expect(matches(system, 'maintenance')).toBe(true)
  expect(matches(system, 'doctor')).toBe(true)
  expect(matches(system, 'troubleshooting')).toBe(true)
})

it('keeps classic free of the redesign-only Usage and System destinations', () => {
  const tabs = items(false).map(row => row.tab)

  expect(tabs).not.toContain('usage')
  expect(tabs).not.toContain('system')
})

it('lands Machines first for machine, gateway, remote, ssh, and cloud', () => {
  for (const query of ['machine', 'machines', 'gateway', 'remote', 'ssh', 'cloud']) {
    expect(topTab(true, query), query).toBe('gateway')
  }
})

it('does not add a duplicate Backup & Transfer page row', () => {
  expect(items(true).some(row => row.tab === 'backup')).toBe(false)
  expect(items(false).some(row => row.tab === 'backup')).toBe(false)
})

it('leaves saved Connections to the top-level row in the redesign', () => {
  const connections = {
    aliases: [],
    icon: items(true)[0].icon,
    id: 'nav-connections',
    keywords: ['connectors', 'apps', 'mcp', 'connections'],
    label: 'Connections',
    tab: 'connections'
  }
  const ranked = (query: string) =>
    [connections, ...items(true)]
      .map(row => ({ row, score: scoreSearchDocument(row, normalizeSearchQuery(query)) }))
      .filter(entry => entry.score > 0)
      .sort((a, b) => b.score - a.score)[0]?.row.tab

  expect(ranked('connections')).toBe('connections')
  expect(ranked('machines')).toBe('gateway')
  expect(matches(items(true).find(row => row.tab === 'gateway')!, 'connection')).toBe(false)
  expect(matches(items(false).find(row => row.tab === 'gateway')!, 'connection')).toBe(true)
})

it('does not let Archived Chats answer for Chats & History’s old word', () => {
  expect(matches(items(true).find(row => row.tab === 'sessions')!, 'sessions')).toBe(false)
})

it('lands the right provider, model, billing, and plugin destination first', () => {
  expect(topTab(true, 'model')).toBe('config:model')
  expect(topTab(true, 'models')).toBe('config:model')
  expect(topTab(true, 'provider')).toBe('providers&pview=accounts')
  expect(topTab(true, 'api key')).toBe('providers&pview=keys')
  expect(topTab(true, 'billing')).toBe('billing')
  expect(topTab(true, 'credits')).toBe('billing')
  expect(topTab(true, 'plan')).toBe('billing')

  for (const query of ['plugin', 'plugins', 'extension', 'extensions']) {
    expect(topTab(true, query), query).toBe('plugins')
  }
})

