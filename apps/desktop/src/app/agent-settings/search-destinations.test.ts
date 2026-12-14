// @vitest-environment jsdom
import { renderHook } from '@testing-library/react'
import { createElement, type ReactNode } from 'react'
import { MemoryRouter } from 'react-router'
import { afterEach, describe, expect, it } from 'vitest'

import { en } from '@/i18n/en'
import { $activeGatewayProfile } from '@/store/profile'
import { $settingsScopeOverride } from '@/store/settings-scope'

import { useAgentSettingsItems } from '../command-palette/agent-settings-items'

import { agentSettingsPageHref, agentSettingsSearchDestinations } from './search-destinations'

describe('agent settings in the settings palette', () => {
  const destinations = agentSettingsSearchDestinations(en, 'en')

  it('labels each page with the agent it belongs to', () => {
    const labels = destinations.map(entry => entry.label)

    expect(labels).toContain('Agent · Instructions')
    expect(labels).toContain('Agent · Model')
    expect(labels).toContain('Agent · Memory')
  })

  it('makes the model page findable by its everyday name', () => {
    const model = destinations.find(entry => entry.id === 'model')

    expect(model?.keywords).toContain('ai model')
    expect(model?.keywords).toContain('llm')
  })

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
