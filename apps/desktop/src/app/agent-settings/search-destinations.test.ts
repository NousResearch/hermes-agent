// @vitest-environment jsdom
import { renderHook } from '@testing-library/react'
import { createElement, type ReactNode } from 'react'
import { MemoryRouter } from 'react-router'
import { afterEach, describe, expect, it } from 'vitest'

import { en } from '@/i18n/en'
import { $activeGatewayProfile } from '@/store/profile'
import { $settingsScopeOverride } from '@/store/settings-scope'

import { useAgentSettingsItems } from '../command-palette/agent-settings-items'

import { agentSettingsPage } from './agent-page-route'
import { agentSettingsPageHref, agentSettingsSearchDestinations } from './search-destinations'

describe('agent settings in the settings palette', () => {
  it('opens the section on the active agent’s own settings page', () => {
    const href = agentSettingsPageHref({ connectionId: 'srv-1', profile: 'scout' }, 'memory')
    const params = new URLSearchParams(href.split('?')[1])

    expect(params.get('agentProfile')).toBe('scout')
    expect(params.get('connection')).toBe('srv-1')
    expect(params.get('panel')).toBe('settings')
    expect(params.get('tab')).toBe('config:memory')
  })

  it('routes non-config pages through their agent tab', () => {
    const href = agentSettingsPageHref({ profile: 'scout' }, 'instructions')
    const params = new URLSearchParams(href.split('?')[1])

    expect(params.get('tab')).toBe('agent:instructions')
  })

  it.each([
    ['approval timeout', 'safety'],
    ['checkpoints', 'safety'],
    ['time zone', 'chat'],
    ['show reasoning', 'chat'],
    ['memory limit', 'memory'],
    ['context engine', 'memory'],
    ['private urls', 'browser'],
    ['read aloud', 'voice']
  ] as const)('finds "%s" on the full %s page, not on its short sheet', (words, section) => {
    // The palette's rule: every typed word is in the label or the keywords.
    const found = agentSettingsSearchDestinations(en, 'en').filter(entry =>
      words.split(' ').every(word => [entry.label, ...entry.keywords].join(' ').toLowerCase().includes(word))
    )

    expect(found.map(entry => entry.id)).toContain(section)

    const href = agentSettingsPageHref({ connectionId: 'srv-1', profile: 'scout' }, section)

    expect(agentSettingsPage(new URLSearchParams(href.split('?')[1]))).toEqual({ kind: 'legacy', section })
  })
})

function renderAgentItems(route: string, portal: boolean) {
  const wrapper = ({ children }: { children: ReactNode }) =>
    createElement(MemoryRouter, { initialEntries: [route] }, children)
  const paths: string[] = []
  const { result } = renderHook(
    () =>
      useAgentSettingsItems(
        path => {
          paths.push(path)

          return () => {}
        },
        'en',
        en,
        portal
      ),
    { wrapper }
  )

  return { items: result.current, paths }
}

describe('agent settings rows in the command palette', () => {
  const originalActive = $activeGatewayProfile.get()

  afterEach(() => {
    $settingsScopeOverride.set(null)
    $activeGatewayProfile.set(originalActive)
  })

  it('lists nothing in the classic shell', () => {
    expect(renderAgentItems('/', false).items).toEqual([])
  })

  it('follows the active agent off Settings, ignoring a stale Applies to override', () => {
    $activeGatewayProfile.set('active')
    $settingsScopeOverride.set('stale')

    const { items, paths } = renderAgentItems('/', true)

    items[0].run()

    expect(new URLSearchParams(paths[0].split('?')[1]).get('agentProfile')).toBe('active')
  })

  it('keeps the Applies to override on Settings', () => {
    $activeGatewayProfile.set('active')
    $settingsScopeOverride.set('scoped')

    const { items, paths } = renderAgentItems('/settings?tab=config:model', true)

    items[0].run()

    expect(new URLSearchParams(paths[0].split('?')[1]).get('agentProfile')).toBe('scoped')
  })
})
