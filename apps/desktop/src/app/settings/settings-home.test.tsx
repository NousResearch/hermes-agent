import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen, within } from '@testing-library/react'
import { MemoryRouter, useLocation } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { PluginSettingsEntry } from '@/contrib/settings-pages'
import { I18nProvider } from '@/i18n'
import { en } from '@/i18n/en'
import { DOCS_URL } from '@/lib/docs'
import type * as ExternalLinkModule from '@/lib/external-link'
import { openExternalLink } from '@/lib/external-link'
import { $commandPaletteOpen, $commandPalettePage, $commandPaletteSeed } from '@/store/command-palette'
import { previewInterfaceMode } from '@/store/interface-mode'
import { $activeGatewayProfile, $profiles } from '@/store/profile'
import { $connection } from '@/store/session'
import { $settingsScopeOverride } from '@/store/settings-scope'
import { $shellChoice } from '@/store/shell-variant'

import type * as PluginSettingsModule from './plugin-settings'
import { redesignSettingsLabels } from './redesign-navigation'
import { redesignNavigationCopy } from './redesign-navigation-copy'
import { $settingsHomeBannerDismissed, SettingsHome } from './settings-home'
import { settingsHomeCopy } from './settings-home-copy'

import { SettingsView } from './index'

const pluginEntries = vi.hoisted(() => ({ current: [] as PluginSettingsEntry[] }))
const servedByCloud = vi.hoisted(() => vi.fn(() => false))

vi.mock('@/lib/hermes-cloud-host', () => ({ servedByHermesCloud: servedByCloud }))

vi.mock('./plugin-settings', async importOriginal => ({
  ...(await importOriginal<typeof PluginSettingsModule>()),
  usePluginSettingsEntries: () => pluginEntries.current
}))

vi.mock('@/lib/external-link', async importOriginal => ({
  ...(await importOriginal<typeof ExternalLinkModule>()),
  openExternalLink: vi.fn()
}))

const copy = settingsHomeCopy('en')
const labels = redesignSettingsLabels(en, redesignNavigationCopy('en'))

function LocationProbe() {
  const { hash, pathname, search } = useLocation()

  return <output data-testid="location">{`${pathname}${search}${hash}`}</output>
}

function renderSettings(initialEntry: string) {
  return render(
    <MemoryRouter initialEntries={[initialEntry]}>
      <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
        <SettingsView onClose={vi.fn()} />
        <LocationProbe />
      </QueryClientProvider>
    </MemoryRouter>
  )
}

function location() {
  const raw = screen.getByTestId('location').textContent ?? ''
  const [pathAndQuery, hash = ''] = raw.split('#')
  const [pathname, query = ''] = pathAndQuery.split('?')

  return { hash, pathname, params: new URLSearchParams(query) }
}

function home() {
  return screen.getByTestId('settings-home')
}

const originalDesktop = window.hermesDesktop

beforeEach(() => {
  $shellChoice.set(true)
  previewInterfaceMode(null)
  $activeGatewayProfile.set('default')
  $profiles.set([])
  $settingsScopeOverride.set(null)
  $connection.set(null)
  $settingsHomeBannerDismissed.set(false)
  $commandPaletteOpen.set(false)
  $commandPalettePage.set(null)
  $commandPaletteSeed.set(null)
  pluginEntries.current = []
  servedByCloud.mockClear()
  servedByCloud.mockReturnValue(false)
  vi.mocked(openExternalLink).mockClear()
  window.hermesDesktop = {
    ...originalDesktop,
    api: vi.fn(async () => ({ ok: false, status: 503, error: 'offline' }))
  } as typeof window.hermesDesktop
})

afterEach(() => {
  cleanup()
  window.hermesDesktop = originalDesktop
  $shellChoice.set(null)
  previewInterfaceMode(null)
  $activeGatewayProfile.set('default')
  $profiles.set([])
  $settingsScopeOverride.set(null)
  $connection.set(null)
  $settingsHomeBannerDismissed.set(false)
  $commandPaletteOpen.set(false)
  $commandPalettePage.set(null)
  $commandPaletteSeed.set(null)
  pluginEntries.current = []
  servedByCloud.mockReset()
})

describe('the full-page Settings home (HADESK-440)', () => {
  it('keeps the same inventory across Simple and Advanced modes', () => {
    const collect = () => [...home().querySelectorAll('.global-settings-link-row')].map(row => row.textContent)
    const { unmount } = renderSettings('/settings')
    const advanced = collect()
    unmount()

    previewInterfaceMode('simple')
    renderSettings('/settings')
    expect(collect()).toEqual(advanced)
  })

  it.each([
    ['Account & Plan', 'billing'],
    ['Usage', 'usage'],
    ['Chats & History', 'sessions'],
    ['Backup & Transfer', 'backup'],
    ['Models & fallbacks', 'config:model'],
    ['Providers & Keys', 'providers'],
    ['Appearance', 'config:appearance'],
    ['Notifications', 'notifications'],
    ['Keyboard Shortcuts', 'keybinds'],
    ['Machines', 'gateway'],
    ['System', 'system'],
    ['About & Updates', 'about'],
    ['Advanced', 'config:advanced']
  ])('opens %s at its existing settings tab', (label, tab) => {
    renderSettings('/settings')
    fireEvent.click(within(home()).getByRole('button', { name: new RegExp(`^${label}`) }))

    const { pathname, params } = location()
    expect(pathname).toBe('/settings')
    expect(params.get('tab')).toBe(tab)
  })

  it('opens Providers & Keys on the standalone Providers page with a Settings breadcrumb and agent scope selector', async () => {
    $activeGatewayProfile.set('research')
    const profiles = [
      {
        has_env: true,
        is_default: true,
        model: null,
        name: 'default',
        path: '/test/default',
        provider: null,
        skill_count: 0
      },
      {
        has_env: false,
        is_default: false,
        model: null,
        name: 'research',
        path: '/test/research',
        provider: null,
        skill_count: 0
      }
    ]
    $profiles.set(profiles)
    window.hermesDesktop = {
      ...originalDesktop,
      api: vi.fn(async (req: { path: string }) => {
        if (req.path.startsWith('/api/env')) {
          return {}
        }

        if (req.path.startsWith('/api/providers/oauth')) {
          return { providers: [] }
        }

        if (req.path.startsWith('/api/profiles')) {
          return { current: 'research', profiles }
        }

        return { ok: false, status: 503, error: 'offline' }
      })
    } as typeof window.hermesDesktop

    const { container } = renderSettings('/settings')
    fireEvent.click(within(home()).getByRole('button', { name: /^Providers & Keys/ }))

    const { pathname, params } = location()
    expect(pathname).toBe('/settings')
    expect(params.get('tab')).toBe('providers')
    expect(params.get('agentProfile')).toBeNull()
    expect(screen.getByRole('heading', { level: 1, name: en.settings.nav.providers })).toBeTruthy()

    // Providers sub-view tabs and the multi-agent "Applies to" scope switcher are both rendered.
    const viewTabs = await screen.findByRole('tablist', { name: en.settings.nav.providers })
    expect(within(viewTabs).getByRole('tab', { name: en.settings.nav.providerCustomEndpoints })).toBeTruthy()
    expect(await screen.findByText(en.settings.profileScope.appliesTo)).toBeTruthy()

    const scopeBar = container.querySelector<HTMLElement>('[data-slot="settings-profile-scope"]')!
    expect(scopeBar).toBeTruthy()
    expect(within(scopeBar).getByRole('button', { name: 'research' }).getAttribute('aria-pressed')).toBe('true')
    expect(within(scopeBar).getByRole('button', { name: 'Hermes' }).getAttribute('aria-pressed')).toBe('false')

    // Switching agents remounts ProvidersSettings for the newly selected profile without leaving Settings.
    fireEvent.click(within(scopeBar).getByRole('button', { name: 'Hermes' }))
    expect(await screen.findByText(en.settings.profileScope.editsProfile('Hermes'))).toBeTruthy()
    const switchedScopeBar = container.querySelector<HTMLElement>('[data-slot="settings-profile-scope"]')!
    expect(within(switchedScopeBar).getByRole('button', { name: 'Hermes' }).getAttribute('aria-pressed')).toBe('true')
    expect(within(switchedScopeBar).getByRole('button', { name: 'research' }).getAttribute('aria-pressed')).toBe(
      'false'
    )

    const breadcrumb = screen.getByRole('navigation', { name: 'Settings' })
    fireEvent.click(within(breadcrumb).getByRole('button', { name: 'Settings' }))
    expect(location().pathname).toBe('/settings')
    expect(location().params.toString()).toBe('')
    expect(home()).toBeTruthy()
  })

  it('names Backup & Transfer as Backup on a Hermes Cloud-served Webapp, and opens its tab', () => {
    servedByCloud.mockReturnValue(true)
    renderSettings('/settings')

    expect(within(home()).queryByRole('button', { name: /^Backup & Transfer/ })).toBeNull()
    fireEvent.click(within(home()).getByRole('button', { name: /^Backup/ }))

    const { pathname, params } = location()
    expect(pathname).toBe('/settings')
    expect(params.get('tab')).toBe('backup')
  })

  it('shows Plugin settings only when plugin settings pages exist, and opens the Plugins tab', () => {
    const firstRender = renderSettings('/settings')
    expect(within(home()).queryByRole('button', { name: /^Plugins/ })).toBeNull()
    firstRender.unmount()

    pluginEntries.current = [
      {
        children: [],
        id: 'weather',
        key: 'weather',
        kind: 'desktop',
        order: 0,
        pluginId: 'weather',
        render: () => null,
        title: 'Weather',
        uid: 'desktop:weather'
      }
    ]
    render(
      <MemoryRouter initialEntries={['/settings']}>
        <I18nProvider configClient={null} initialLocale="en">
          <SettingsHome />
          <LocationProbe />
        </I18nProvider>
      </MemoryRouter>
    )
    fireEvent.click(within(home()).getByRole('button', { name: /^Plugins/ }))

    const { pathname, params } = location()
    expect(pathname).toBe('/settings')
    expect(params.get('tab')).toBe('plugins')
  })

  it('opens Documentation externally', () => {
    renderSettings('/settings')
    fireEvent.click(within(home()).getByRole('button', { name: /^Documentation/ }))

    expect(openExternalLink).toHaveBeenCalledWith(DOCS_URL)
  })

  it('opens the settings palette from the header search', () => {
    renderSettings('/settings')
    fireEvent.click(screen.getByRole('button', { name: 'Search settings' }))

    expect($commandPaletteOpen.get()).toBe(true)
    expect($commandPalettePage.get()).toBe('settings')
  })

  it('shows the first-visit banner, then swaps to the dismissed description and agent link', () => {
    renderSettings('/settings')

    expect(screen.getByText(copy.description.firstVisit)).toBeTruthy()
    expect(screen.getByText(copy.banner.title)).toBeTruthy()
    expect(screen.getByTestId('settings-home-banner')).toBeTruthy()
    expect(screen.queryByTestId('settings-home-agent-settings-link')).toBeNull()

    fireEvent.click(screen.getByRole('button', { name: copy.banner.dismiss }))

    expect(screen.queryByText(copy.banner.title)).toBeNull()
    expect(screen.getByText(copy.description.dismissed)).toBeTruthy()
    expect(screen.getByTestId('settings-home-agent-settings-link')).toBeTruthy()
    expect(screen.getByRole('button', { name: copy.agentSettingsLink })).toBeTruthy()
    expect(screen.queryByTestId('settings-home-banner')).toBeNull()
    expect($settingsHomeBannerDismissed.get()).toBe(true)
  })

  it('opens the Agents page from the first-visit banner', () => {
    $activeGatewayProfile.set('research')
    renderSettings('/settings')
    fireEvent.click(screen.getByRole('button', { name: copy.banner.agentSettings }))

    const { pathname, params } = location()
    expect(pathname).toBe('/profiles')
    expect(params.toString()).toBe('')
  })

  it('opens the Agents page from the dismissed header link', () => {
    $activeGatewayProfile.set('research')
    renderSettings('/settings')
    fireEvent.click(screen.getByRole('button', { name: copy.banner.dismiss }))
    fireEvent.click(screen.getByRole('button', { name: copy.agentSettingsLink }))

    const { pathname, params } = location()
    expect(pathname).toBe('/profiles')
    expect(params.toString()).toBe('')
  })

  it('accepts an explicit home state', () => {
    renderSettings('/settings?tab=home')

    expect(home()).toBeTruthy()
    expect(screen.getByRole('heading', { level: 1, name: 'Settings' })).toBeTruthy()
  })
})

describe('Settings detail pages after the home lands', () => {
  it('keeps /settings?tab=appearance on its detail page, with a Settings breadcrumb back home', () => {
    renderSettings('/settings?tab=config:appearance')

    expect(screen.queryByTestId('settings-home')).toBeNull()
    expect(
      screen.getByRole('heading', {
        level: 1,
        name: labels['config:appearance']
      })
    ).toBeTruthy()

    const breadcrumb = screen.getByRole('navigation', { name: 'Settings' })
    expect(within(breadcrumb).getByText(labels['config:appearance'])).toBeTruthy()
    fireEvent.click(within(breadcrumb).getByRole('button', { name: 'Settings' }))

    expect(location().pathname).toBe('/settings')
    expect(location().params.toString()).toBe('')
    expect(home()).toBeTruthy()
  })

  it('keeps the System hash deep link working and adds the same breadcrumb', () => {
    renderSettings('/settings?tab=system#logs')

    expect(screen.queryByTestId('settings-home')).toBeNull()
    expect(screen.getByRole('heading', { level: 1, name: labels.system })).toBeTruthy()
    expect(location().hash).toBe('logs')

    const breadcrumb = screen.getByRole('navigation', { name: 'Settings' })
    fireEvent.click(within(breadcrumb).getByRole('button', { name: 'Settings' }))
    expect(location().pathname).toBe('/settings')
  })

  it('keeps the Advanced sub-page deep link working', () => {
    renderSettings('/settings?tab=config:advanced&page=runtime')

    expect(screen.queryByTestId('settings-home')).toBeNull()
    expect(
      screen.getByRole('heading', {
        level: 1,
        name: labels['config:advanced']
      })
    ).toBeTruthy()
    expect(screen.getByRole('navigation', { name: 'Settings' })).toBeTruthy()
  })
})
