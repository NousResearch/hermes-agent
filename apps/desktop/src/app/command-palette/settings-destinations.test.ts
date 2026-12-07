import { expect, it } from 'vitest'

import { TRANSLATIONS } from '@/i18n'
import { normalize } from '@/lib/text'

import { redesignSettingsLabels } from '../settings/redesign-navigation'
import { redesignNavigationCopy } from '../settings/redesign-navigation-copy'

import { settingsDestinationItems } from './settings-destinations'

const copy = redesignNavigationCopy('en')
const rail = redesignSettingsLabels(TRANSLATIONS.en, copy)

const items = (portal: boolean) =>
  settingsDestinationItems({
    copy,
    gatewayKeywords: ['machine', 'machines', 'connection', 'connections'],
    idPrefix: 'set',
    portal,
    t: TRANSLATIONS.en
  })

/** The palette's AND ranking over a row's visible label and its keywords. */
const matches = (row: { keywords: string[]; label: string }, query: string) => {
  const terms = normalize(query).split(/\s+/).filter(Boolean)
  const haystack = normalize([row.label, ...row.keywords].join(' '))

  return terms.every(term => haystack.includes(term))
}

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

it.each([true, false])('offers Tools & Keys › Custom in both shells (portal: %s)', portal => {
  const custom = items(portal).find(row => row.tab === 'keys&kview=custom')!

  expect(custom.id).toBe('set-keys&kview=custom')
  expect(custom.label).toBe(TRANSLATIONS.en.settings.nav.keysCustom)

  for (const query of ['custom', 'env', '.env', 'secrets', 'variables']) {
    expect(matches(custom, query)).toBe(true)
  }
})

it('keeps classic free of the redesign-only Usage and System destinations', () => {
  const tabs = items(false).map(row => row.tab)

  expect(tabs).not.toContain('usage')
  expect(tabs).not.toContain('system')
})

