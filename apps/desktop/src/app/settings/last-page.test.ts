// @vitest-environment jsdom
import { afterEach, describe, expect, it } from 'vitest'

import type { HermesConnection } from '@/global'
import { $localModelsEnabled } from '@/store/local-models-flag'
import { $connection } from '@/store/session'
import { $shellChoice } from '@/store/shell-variant'

import {
  clearRememberedSettingsPage,
  rememberedSettingsPage,
  rememberSettingsPage,
  settingsDestination,
  settingsEntryRoute
} from './last-page'

const paramsOf = (search: string | null) => new URLSearchParams(search ?? '')

afterEach(() => {
  clearRememberedSettingsPage()
  $shellChoice.set(null)
  $localModelsEnabled.set(false)
  $connection.set(null)
})

describe('remembering the last Settings page (HADESK-1366)', () => {
  it('reopens the last detail page when Settings is opened from a chat', () => {
    $shellChoice.set(true)
    rememberSettingsPage('?tab=config:model&page=main')

    const route = settingsEntryRoute('/chat/session-1')
    expect(route.startsWith('/settings?')).toBe(true)
    expect(paramsOf(route.slice('/settings?'.length)).get('tab')).toBe('config:model')
    expect(paramsOf(route.slice('/settings?'.length)).get('page')).toBe('main')
  })

  it('keeps the destination, not one-off search and filter params', () => {
    $shellChoice.set(true)
    rememberSettingsPage(
      '?tab=providers&pview=keys&session=abc&field=OPENAI_API_KEY&setting=providers.keys&focus=1&agent=default'
    )

    const remembered = paramsOf(rememberedSettingsPage())
    expect(remembered.get('tab')).toBe('providers')
    expect(remembered.get('pview')).toBe('keys')
    expect([...remembered.keys()].sort()).toEqual(['pview', 'tab'])
  })

  it('lets an explicit deep link replace the remembered page', () => {
    $shellChoice.set(true)
    rememberSettingsPage('?tab=gateway&page=connection')
    rememberSettingsPage('?tab=providers&pview=keys')

    const remembered = paramsOf(rememberedSettingsPage())
    expect(remembered.get('tab')).toBe('providers')
    expect(remembered.get('pview')).toBe('keys')
  })

  it('clears the remembered page on an explicit Portal Settings home visit, while agent pages leave it alone', () => {
    $shellChoice.set(true)
    rememberSettingsPage('?tab=config:workspace&page=projects')

    rememberSettingsPage('?agentProfile=default&panel=settings')
    expect(paramsOf(rememberedSettingsPage()).get('tab')).toBe('config:workspace')
    expect(settingsEntryRoute({ pathname: '/settings', search: '?agentProfile=default' })).toBe(
      '/settings?tab=config%3Aworkspace&page=projects'
    )

    rememberSettingsPage('')
    expect(rememberedSettingsPage()).toBeNull()

    rememberSettingsPage('?tab=config:workspace&page=projects')
    rememberSettingsPage('?tab=home')
    expect(rememberedSettingsPage()).toBeNull()
    expect(settingsEntryRoute('/chat/session-1')).toBe('/settings')
  })

  it('drops cross-tab leaked or invalid sub-view params', () => {
    $shellChoice.set(false)
    rememberSettingsPage('?tab=keys&pview=keys&kview=custom&bview=plans')

    const remembered = paramsOf(rememberedSettingsPage())
    expect(remembered.get('tab')).toBe('keys')
    expect(remembered.get('kview')).toBe('custom')
    expect(remembered.get('pview')).toBeNull()
    expect(remembered.get('bview')).toBeNull()

    rememberSettingsPage('?tab=billing&bview=bogus')
    expect(paramsOf(rememberedSettingsPage()).get('bview')).toBeNull()
  })

  it('falls back to the Settings home for an unknown tab or a deleted subpage', () => {
    $shellChoice.set(true)
    rememberSettingsPage('?tab=gone')
    expect(rememberedSettingsPage()).toBeNull()
    expect(settingsEntryRoute('/chat/session-1')).toBe('/settings')

    rememberSettingsPage('?tab=config:model&page=deleted-page')
    expect(rememberedSettingsPage()).toBeNull()
    expect(settingsEntryRoute('/chat/session-1')).toBe('/settings')
  })

  it('reads HashRouter’s location when no pathname is passed', () => {
    $shellChoice.set(true)
    rememberSettingsPage('?tab=providers&pview=accounts')

    window.location.hash = '#/chat/session-1'
    expect(settingsEntryRoute()).toBe('/settings?tab=providers&pview=accounts')

    window.location.hash = '#/settings?tab=providers'
    expect(settingsEntryRoute()).toBe('/settings')

    window.location.hash = ''
  })

  it('always lands on the Settings home when pressed from inside Settings', () => {
    $shellChoice.set(true)
    rememberSettingsPage('?tab=config:model&page=main')

    expect(settingsEntryRoute('/settings')).toBe('/settings')
  })

  it('never restores a redesign-only page after switching to the classic shell', () => {
    $shellChoice.set(true)
    rememberSettingsPage('?tab=usage')
    expect(rememberedSettingsPage()).not.toBeNull()

    $shellChoice.set(false)
    expect(rememberedSettingsPage()).toBeNull()
    expect(settingsEntryRoute('/chat/session-1')).toBe('/settings')

    // A classic visit to the same tab is not remembered in the first place.
    clearRememberedSettingsPage()
    rememberSettingsPage('?tab=system')
    expect(rememberedSettingsPage()).toBeNull()
  })

  it('drops Web access when the connection is remote', () => {
    $shellChoice.set(false)
    $connection.set({ mode: 'remote' } as HermesConnection)
    rememberSettingsPage('?tab=web-access')

    expect(rememberedSettingsPage()).toBeNull()
    expect(settingsDestination('?tab=web-access')).toBeNull()
  })

  it('drops a local-models sub-view when the --local flag is off', () => {
    $shellChoice.set(false)
    rememberSettingsPage('?tab=providers&pview=local')
    expect(paramsOf(rememberedSettingsPage()).get('pview')).toBeNull()
    expect(paramsOf(rememberedSettingsPage()).get('tab')).toBe('providers')

    $localModelsEnabled.set(true)
    rememberSettingsPage('?tab=providers&pview=local')
    expect(paramsOf(rememberedSettingsPage()).get('pview')).toBe('local')
  })

  it('remembers where the merged Connections alias lands', () => {
    $shellChoice.set(false)
    rememberSettingsPage('?tab=connections&page=connection')

    const remembered = paramsOf(rememberedSettingsPage())
    expect(remembered.get('tab')).toBe('gateway')
    expect(remembered.get('page')).toBe('connection')
  })
})
