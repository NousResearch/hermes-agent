import { QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { type ComponentProps, useState } from 'react'
import { MemoryRouter, useLocation } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $pluginDecisions, $pluginRecords, dropPlugin, patchPlugin, publishPlugin } from '@/contrib/plugins-store'
import { I18nProvider, TRANSLATIONS } from '@/i18n'
import { queryClient } from '@/lib/query-client'
import {
  clearAgentPluginRestartRequired,
  clearAgentPluginRestartsForConnectionSwitch
} from '@/store/agent-plugin-restart'
import {
  $agentPluginBusy,
  $agentPlugins,
  $agentPluginsError,
  $agentPluginsOwnerKey,
  $agentPluginsProfile,
  $agentPluginsStatus,
  type GatewayRequest,
  toggleAgentPlugin
} from '@/store/agent-plugins'
import { $confirmRequest, settleConfirm } from '@/store/confirm'
import { $notifications } from '@/store/notifications'
import { $pluginInstallRequest, closePluginInstallRequest } from '@/store/plugin-install-request'
import { $connection, $gatewayState } from '@/store/session'
import { $shellChoice } from '@/store/shell-variant'

import { PageSearchShell } from '../../page-search-shell'
import { SettingsOwnerContext } from '../../settings/profile-scope'
import { parseCatalog } from '../catalog/catalog-data'
import { $catalogCardView } from '../catalog/store'

import { pluginControlGroup, PluginsTab } from './plugins-tab'

const requestGateway = vi.fn(async (_method: string, _params?: Record<string, unknown>): Promise<unknown> => ({
  plugins: $agentPlugins.get()
}))

// The shell owns search; exercise the same controlled composition as CapabilitiesView.
function PluginsHarness({ query: initialQuery, ...props }: ComponentProps<typeof PluginsTab>) {
  const [query, setQuery] = useState(initialQuery ?? '')

  return (
    <PageSearchShell onSearchChange={setQuery} searchHidden searchPlaceholder="Search plugins" searchValue={query}>
      <PluginsTab {...props} onQueryChange={setQuery} query={query} />
    </PageSearchShell>
  )
}

function renderPlugins(props: ComponentProps<typeof PluginsTab>) {
  $agentPluginsProfile.set(typeof props.profile === 'string' ? props.profile : (props.profile?.profile ?? null))
  $agentPluginsOwnerKey.set(undefined)

  return render(
    <QueryClientProvider client={queryClient}>
      <PluginsHarness {...props} />
    </QueryClientProvider>
  )
}

const weatherEntry = {
  name: 'weather-plugin',
  repo: 'https://github.com/example/weather-plugin',
  sha: 'a'.repeat(40),
  subdir: '',
  tier: 'community',
  category: 'weather',
  description: 'Local weather forecasts'
}

function seedCatalog(entries = [weatherEntry]) {
  queryClient.setQueryData(['public-catalog', 'plugins'], parseCatalog('plugins', entries))
}

async function selectCatalogEntry(name: string) {
  fireEvent.click((await screen.findAllByRole('button', { name }))[0])
  expect(screen.getAllByRole('heading', { name }).length).toBeGreaterThan(0)
}

const connectionFixture = {
  baseUrl: 'http://localhost',
  isFullscreen: false,
  logs: [],
  nativeOverlayWidth: 0,
  token: '',
  windowButtonPosition: null,
  wsUrl: ''
}

vi.mock('@/app/gateway/hooks/use-gateway-request', () => ({
  useGatewayRequest: () => ({ requestGateway })
}))

// An embedded owner's `useSettingsGatewayRequest` wraps `requestGatewayForAgent`;
// route it through the same test double so an agent page loads its own list.
vi.mock('@/store/gateway', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  requestGatewayForAgent: (
    _connectionId: unknown,
    _profile: unknown,
    method: string,
    params?: Record<string, unknown>
  ) => requestGateway(method, params)
}))

const runGatewayRestart = vi.fn(async (..._args: unknown[]) => true)

vi.mock('@/store/system-actions', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  runGatewayRestart: (...args: unknown[]) => runGatewayRestart(...args)
}))

const uninstallDiskPlugin = vi.fn(async (_id: string) => ({ ok: true }))

const setEnvVar = vi.fn(async (..._args: unknown[]) => ({}))

const openExternalLink = vi.fn((_href: string) => {})

vi.mock('@/lib/external-link', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  openExternalLink: (href: string) => openExternalLink(href)
}))

vi.mock('@/api/config', () => ({ setEnvVar: (...args: unknown[]) => setEnvVar(...args) }))

vi.mock('@/contrib/runtime-loader', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  uninstallDiskPlugin: (id: string) => uninstallDiskPlugin(id)
}))

// App-level plugin switches must never change a selected agent's toolsets.
const setToolsetEnabled = vi.fn(async (..._args: unknown[]) => ({ enabled: true, name: 'kanban', ok: true }))
const getToolsets = vi.fn(async (..._args: unknown[]): Promise<{ enabled: boolean; name: string }[]> => [])

vi.mock('@/api/toolsets', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  getToolsets: (...args: unknown[]) => getToolsets(...args),
  setToolsetEnabled: (...args: unknown[]) => setToolsetEnabled(...(args as Parameters<typeof setToolsetEnabled>))
}))

beforeEach(() => {
  $shellChoice.set(true)
  $gatewayState.set('open')
  $pluginRecords.set({})
  $agentPluginBusy.set(null)
  $agentPlugins.set([])
  $agentPluginsProfile.set(null)
  $agentPluginsOwnerKey.set(undefined)
  $agentPluginsStatus.set('ready')
  $agentPluginsError.set(null)
  clearAgentPluginRestartRequired()
  $notifications.set([])
  $catalogCardView.set(false)
  seedCatalog([])
  closePluginInstallRequest()
  requestGateway.mockReset()
  requestGateway.mockImplementation(async () => ({ plugins: $agentPlugins.get() }))
  setEnvVar.mockClear()
  setToolsetEnabled.mockReset()
  setToolsetEnabled.mockResolvedValue({ enabled: true, name: 'kanban', ok: true })
  getToolsets.mockReset()
  getToolsets.mockResolvedValue([])
})

afterEach(() => {
  cleanup()
  $shellChoice.set(null)
  settleConfirm(false)
  $connection.set(null)
  queryClient.clear()
  vi.unstubAllGlobals()
})

describe('pluginControlGroup', () => {
  it('renders nothing when no control applies, and one control bare', () => {
    expect(pluginControlGroup([null, false, undefined])).toBeNull()

    const single = <button type="button">One</button>
    expect(pluginControlGroup([single, null])).toBe(single)
  })

  it('groups several controls in one inline flex row', () => {
    render(
      <>
        {pluginControlGroup([
          <button key="a" type="button">A</button>,
          <button key="b" type="button">B</button>
        ])}
      </>
    )

    const first = screen.getByRole('button', { name: 'A' })
    expect(first.parentElement?.className).toContain('inline-flex')
    expect(first.parentElement?.className).toContain('gap-2')
    expect(screen.getByRole('button', { name: 'B' }).parentElement).toBe(first.parentElement)
  })
})

describe('PluginsTab', () => {
  it('opens a non-first installed deep-link target from Browse and keeps that selection after consuming the link', async () => {
    Element.prototype.scrollIntoView = vi.fn()
    $agentPlugins.set(
      ['alpha', 'omega'].map(name => ({
        key: name,
        name,
        description: `${name} plugin`,
        source: 'git',
        status: 'enabled',
        version: '1'
      }))
    )
    seedCatalog()

    function Location() {
      return <output data-testid="route">{useLocation().search}</output>
    }

    render(
      <QueryClientProvider client={queryClient}>
        <MemoryRouter initialEntries={['/capabilities?tab=plugins&plugin=omega']}>
          <Location />
          <PluginsHarness profile="workbot" query="nothing-matches" />
        </MemoryRouter>
      </QueryClientProvider>
    )
    await screen.findByRole('switch', { name: 'Agent: omega' })
    await waitFor(() => expect(screen.getByTestId('route').textContent).toBe('?tab=plugins'))
    expect(screen.getByRole<HTMLInputElement>('textbox', { name: 'Search plugins' }).value).toBe('')
    expect(screen.getByRole('switch', { name: 'Agent: omega' })).toBeTruthy()
    fireEvent.click(screen.getByRole('button', { name: 'alpha', pressed: false }))
    expect(screen.getByRole('switch', { name: 'Agent: alpha' })).toBeTruthy()
  })

  it('renders declared server pills and the unavailable sentence under the description', () => {
    $agentPlugins.set([
      {
        description: 'A test plugin',
        key: 'demo-plugin',
        name: 'demo-plugin',
        servers: [
          { name: 'ready-server', sentence: '', state: 'connected' },
          {
            name: 'setup-server',
            sentence: 'Example App is not installed. Install Example App, then try again.',
            state: 'missing_app'
          }
        ],
        source: 'git',
        status: 'enabled',
        version: '1.0.0'
      }
    ])

    renderPlugins({ profile: 'workbot' })

    expect(screen.getByTestId('server-pill-ready-server')).toBeTruthy()
    expect(screen.getByTestId('server-pill-setup-server')).toBeTruthy()
    expect(screen.getByText('Example App is not installed. Install Example App, then try again.')).toBeTruthy()
    expect(screen.getByRole('switch', { name: 'Agent: demo-plugin' }).getAttribute('aria-checked')).toBe('true')
  })

  it('hides bundled plugins (managed from their own surfaces)', () => {
    $agentPlugins.set([
      {
        description: '',
        key: 'image_gen/fal',
        name: 'fal',
        source: 'bundled',
        status: 'enabled',
        version: ''
      }
    ])

    renderPlugins({ profile: null })

    expect(screen.queryByText('fal')).toBeNull()
    expect(screen.queryByRole('row')).toBeNull()
    expect(screen.getByText('No matches')).toBeTruthy()
  })

  // A desktop half can only be copied out of a backend that runs on THIS
  // machine; against a remote one the reconcile is a structural no-op, so the
  // row must say so instead of pending forever (#114079).
  it('marks a remote-backend desktop half unavailable instead of forever copying', () => {
    $connection.set({ ...connectionFixture, mode: 'remote' })
    $agentPlugins.set([
      {
        description: '',
        has_desktop_half: true,
        key: 'nous-prices',
        name: 'nous-prices',
        source: 'catalog',
        status: 'enabled',
        version: '1'
      }
    ])

    renderPlugins({ profile: null })

    const detail = within(screen.getByRole('row', { name: /^nous-prices/ }))
    expect(detail.getByText('unavailable (remote backend)')).toBeTruthy()
    expect(detail.queryByText('copying…')).toBeNull()
  })

  it('keeps the pending desktop-half state on a local backend', () => {
    $agentPlugins.set([
      {
        description: '',
        has_desktop_half: true,
        key: 'nous-prices',
        name: 'nous-prices',
        source: 'catalog',
        status: 'enabled',
        version: '1'
      }
    ])

    renderPlugins({ profile: null })

    const detail = within(screen.getByRole('row', { name: /^nous-prices/ }))
    expect(detail.getByText('copying…')).toBeTruthy()
    expect(detail.queryByText('unavailable (remote backend)')).toBeNull()
  })

  it('renders a unified package as ONE row with a Desktop switch and an Agent switch', () => {
    $pluginRecords.set({
      media: { id: 'media', name: 'Media Studio', kind: 'disk', status: 'loaded', packageName: 'hermes-media-studio' }
    })
    $agentPlugins.set([
      {
        description: '',
        key: 'hermes-media-studio',
        name: 'hermes-media-studio',
        source: 'git',
        status: 'disabled',
        version: '1'
      }
    ])

    renderPlugins({ profile: 'workbot', scopeLabel: 'workbot' })

    expect(screen.getAllByTestId(/^plugin-row-/)).toHaveLength(1)
    expect(screen.getByText('Agent + Desktop')).toBeTruthy()
    expect(screen.getByRole('switch', { name: 'Desktop: Media Studio' }).getAttribute('aria-checked')).toBe('true')
    expect(screen.getByRole('switch', { name: 'Agent: Media Studio' }).getAttribute('aria-checked')).toBe('false')
  })

  it('offers "Install here" for a desktop half whose agent half is not in the selected profile', async () => {
    $pluginRecords.set({
      media: {
        id: 'media',
        name: 'Media Studio',
        kind: 'disk',
        status: 'loaded',
        packageName: 'hermes-media-studio',
        packageOrigin: { repo: 'https://github.com/NousResearch/hermes-media-studio.git', sha: 'abc' }
      }
    })

    renderPlugins({ profile: 'workbot', scopeLabel: 'workbot' })

    expect(screen.queryByRole('switch', { name: /^Agent:/ })).toBeNull()
    screen.getByRole('button', { name: 'Install here' }).click()
    // Pre-filled from the package marker: repo + pinned sha, agent half only.
    await waitFor(() => {
      expect($pluginInstallRequest.get()).toMatchObject({
        legacyHint: 'agent',
        profile: 'workbot',
        repo: 'https://github.com/NousResearch/hermes-media-studio.git',
        sha: 'abc'
      })
    })
  })

  it('badges "Install here" with the catalog tier of the package it came from', async () => {
    seedCatalog([{ ...weatherEntry, name: 'hermes-media-studio', tier: 'official' }])
    $pluginRecords.set({
      media: {
        id: 'media',
        name: 'Media Studio',
        kind: 'disk',
        status: 'loaded',
        packageName: 'hermes-media-studio',
        packageOrigin: {
          catalogName: 'hermes-media-studio',
          repo: 'https://github.com/NousResearch/hermes-media-studio.git',
          sha: 'abc'
        }
      }
    })

    renderPlugins({ profile: 'workbot', scopeLabel: 'workbot' })
    screen.getByRole('button', { name: 'Install here' }).click()

    await waitFor(() => {
      expect($pluginInstallRequest.get()).toMatchObject({ catalogName: 'hermes-media-studio', tier: 'official' })
    })
  })

  it('disables "Install here" when the package has no known origin (hand-copied folder)', () => {
    $pluginRecords.set({
      media: { id: 'media', name: 'Media Studio', kind: 'disk', status: 'loaded', packageName: 'hermes-media-studio' }
    })

    renderPlugins({ profile: 'workbot', scopeLabel: 'workbot' })

    expect((screen.getByRole('button', { name: 'Install here' }) as HTMLButtonElement).disabled).toBe(true)
  })

  it('copies a catalog install link for a plugin that came from the catalog', async () => {
    const writeText = vi.fn().mockResolvedValue(undefined)
    Object.defineProperty(navigator, 'clipboard', { configurable: true, value: { writeText } })
    $agentPlugins.set([
      {
        description: 'A test plugin',
        key: 'demo-plugin',
        name: 'demo-plugin',
        source: 'catalog',
        status: 'enabled',
        version: '1',
        catalog_name: 'demo-plugin'
      }
    ])

    renderPlugins({ profile: 'workbot' })

    fireEvent.click(screen.getByRole('button', { name: 'Copy an install link for demo-plugin' }))
    await waitFor(() => expect(writeText).toHaveBeenCalledWith('hermes://plugin/install?catalog=demo-plugin'))
  })

  it('copies a git install link for a package with a git remote and no catalog entry', async () => {
    const writeText = vi.fn().mockResolvedValue(undefined)
    Object.defineProperty(navigator, 'clipboard', { configurable: true, value: { writeText } })
    $pluginRecords.set({
      media: {
        id: 'media',
        name: 'Media Studio',
        kind: 'disk',
        status: 'loaded',
        packageName: 'hermes-media-studio',
        packageOrigin: { repo: 'https://github.com/NousResearch/hermes-media-studio.git', sha: 'abc' }
      }
    })
    $agentPlugins.set([
      {
        description: '',
        key: 'hermes-media-studio',
        name: 'hermes-media-studio',
        source: 'git',
        status: 'disabled',
        version: '1'
      }
    ])

    renderPlugins({ profile: 'workbot', scopeLabel: 'workbot' })

    fireEvent.click(screen.getByRole('button', { name: 'Copy an install link for Media Studio' }))
    await waitFor(() =>
      expect(writeText).toHaveBeenCalledWith(
        'hermes://plugin/install?repo=https%3A%2F%2Fgithub.com%2FNousResearch%2Fhermes-media-studio.git'
      )
    )
  })

  it('points a hand-copied local plugin at the catalog publish flow instead of a link', () => {
    $agentPlugins.set([
      {
        description: 'My own plugin',
        key: 'local-plugin',
        name: 'local-plugin',
        source: 'user',
        status: 'enabled',
        version: '1'
      }
    ])

    renderPlugins({ profile: 'workbot' })

    expect(screen.queryByRole('button', { name: /Copy an install link/ })).toBeNull()
    fireEvent.click(screen.getByRole('button', { name: 'Publish local-plugin to the Hermes plugin catalog' }))
    expect(openExternalLink).toHaveBeenCalledWith('https://github.com/NousResearch/hermes-agent/compare')
  })

  it('offers no share affordance for a bundled desktop plugin', () => {
    $pluginRecords.set({ core: { id: 'core', name: 'Core Pane', kind: 'bundled', status: 'loaded' } })

    renderPlugins({ profile: 'workbot' })

    expect(screen.queryByRole('button', { name: /Copy an install link/ })).toBeNull()
    expect(screen.queryByRole('button', { name: /Publish .* to the Hermes plugin catalog/ })).toBeNull()
  })

  it('loads the plugin list scoped to the selected profile', () => {
    renderPlugins({ profile: 'workbot' })

    expect(requestGateway).toHaveBeenCalledWith(
      'plugins.manage',
      expect.objectContaining({ action: 'list', profile: 'workbot' })
    )
  })

  it.each([false, true])('opens the scoped native install dialog from the selected entry (cards=%s)', async cards => {
    $catalogCardView.set(cards)
    seedCatalog([
      { ...weatherEntry, name: 'other-plugin', repo: 'https://github.com/example/other-plugin' },
      weatherEntry
    ])
    renderPlugins({ profile: 'workbot' })

    await selectCatalogEntry(weatherEntry.name)
    expect($pluginInstallRequest.get()).toBeNull()
    fireEvent.click(screen.getByRole('button', { name: `Install ${weatherEntry.name}` }))

    expect($pluginInstallRequest.get()).toMatchObject({
      catalogName: weatherEntry.name,
      repo: weatherEntry.repo,
      profile: 'workbot',
      sha: weatherEntry.sha
    })
  })

  it('shows installed plugins in list/detail mode and filters them through the parent search', () => {
    $pluginRecords.set({
      clock: { id: 'clock', name: 'Clock', kind: 'disk', status: 'loaded' },
      weather: { id: 'weather', name: 'Weather', kind: 'disk', status: 'loaded' }
    })
    renderPlugins({ profile: null })

    expect(screen.getByRole('button', { name: 'Clock', pressed: true })).toBeTruthy()
    expect(screen.getByRole('switch', { name: 'Desktop: Clock' })).toBeTruthy()
    fireEvent.click(screen.getByRole('button', { name: 'Weather', pressed: false }))
    expect(screen.getByRole('switch', { name: 'Desktop: Weather' })).toBeTruthy()
    expect(screen.queryByRole('dialog')).toBeNull()

    fireEvent.change(screen.getByRole('textbox', { name: 'Search plugins' }), { target: { value: 'Clock' } })
    expect(screen.queryByRole('button', { name: 'Weather', pressed: false })).toBeNull()
    expect(screen.getByRole('switch', { name: 'Desktop: Clock' })).toBeTruthy()
  })

  it('toggles by canonical key through plugins.manage', async () => {
    $agentPlugins.set([
      {
        description: '',
        key: 'image_gen/legacy',
        name: 'Legacy plugin',
        source: 'user',
        status: 'disabled',
        version: '0.20.0'
      }
    ])
    requestGateway.mockImplementation(async (_method, params) =>
      params?.action === 'toggle'
        ? { ok: true, plugin: { key: 'image_gen/legacy', name: 'Legacy plugin', status: 'enabled' } }
        : { plugins: $agentPlugins.get() }
    )

    renderPlugins({ profile: null })

    screen.getByRole('switch', { name: 'Agent: Legacy plugin' }).click()

    await waitFor(() =>
      expect(requestGateway).toHaveBeenCalledWith(
        'plugins.manage',
        expect.objectContaining({ action: 'toggle', key: 'image_gen/legacy', enable: true })
      )
    )
  })

  it.each([false, true])(
    'only classic couples an agent plugin to its desktop half (redesigned=%s)',
    async redesigned => {
      $shellChoice.set(redesigned)
      publishPlugin(
        { id: 'meter-ui', name: 'Meter', kind: 'disk', status: 'disabled', packageName: 'meter' },
        { activate: () => patchPlugin('meter-ui', { status: 'loaded' }), deactivate: () => undefined }
      )
      $agentPlugins.set([
        { description: '', key: 'meter', name: 'meter', source: 'git', status: 'not enabled', version: '1' }
      ])
      requestGateway.mockImplementation((async (_method: string, params?: { action?: string }) =>
        params?.action === 'toggle'
          ? { ok: true, plugin: { key: 'meter', name: 'meter', status: 'enabled' } }
          : { plugins: [] }) as never)

      renderPlugins({ profile: null })

      screen.getByRole('switch', { name: 'Agent: Meter' }).click()

      await waitFor(() =>
        expect(requestGateway).toHaveBeenCalledWith(
          'plugins.manage',
          expect.objectContaining({ action: 'toggle', key: 'meter', enable: true })
        )
      )
      await waitFor(() =>
        expect(screen.getByRole('switch', { name: 'Desktop: Meter' }).getAttribute('aria-checked')).toBe(
          redesigned ? 'false' : 'true'
        )
      )

      if (redesigned) {
        expect($pluginDecisions.get()['meter-ui']).not.toBe(true)
      } else {
        expect($pluginDecisions.get()['meter-ui']).toBe(true)
      }

      requestGateway.mockImplementation(async () => ({ plugins: [] }))
      $pluginDecisions.set({})
    }
  )

  it.each([false, true])(
    'the inventory’s one package switch turns both halves on and off (redesigned=%s)',
    async redesigned => {
      $shellChoice.set(redesigned)
      publishPlugin(
        { id: 'meter-ui', name: 'Meter', kind: 'disk', status: 'disabled', packageName: 'meter' },
        { activate: () => patchPlugin('meter-ui', { status: 'loaded' }), deactivate: () => undefined }
      )
      $agentPlugins.set([
        { description: '', key: 'meter', name: 'meter', source: 'git', status: 'not enabled', version: '1' }
      ])
      requestGateway.mockImplementation((async (_method: string, params?: { action?: string }) =>
        params?.action === 'toggle'
          ? { ok: true, plugin: { key: 'meter', name: 'meter', status: 'enabled' } }
          : { plugins: [] }) as never)

      // The redesign's Capabilities inventory renders without agent controls; classic with them.
      renderPlugins({ agentControls: !redesigned, profile: 'workbot' })

      const card = screen.getByRole('switch', { name: 'Meter' })
      expect(card.getAttribute('aria-checked')).toBe('false')

      card.click()

      await waitFor(() =>
        expect(requestGateway).toHaveBeenCalledWith(
          'plugins.manage',
          expect.objectContaining({ action: 'toggle', key: 'meter', enable: true })
        )
      )
      expect($pluginDecisions.get()['meter-ui']).toBe(true)
      requestGateway.mockImplementation(async () => ({ plugins: [] }))
      $pluginDecisions.set({})
    }
  )

  it('an agent’s own Plugins column switches only that agent’s half, over the inventory', async () => {
    $shellChoice.set(true)
    publishPlugin(
      { id: 'meter-ui', name: 'Meter', kind: 'disk', status: 'loaded', packageName: 'meter' },
      { activate: () => undefined, deactivate: () => patchPlugin('meter-ui', { status: 'disabled' }) }
    )
    $agentPlugins.set([
      { description: '', key: 'meter', name: 'meter', source: 'git', status: 'enabled', version: '1' }
    ])
    requestGateway.mockImplementation((async (_method: string, params?: { action?: string }) =>
      params?.action === 'toggle'
        ? { ok: true, plugin: { key: 'meter', name: 'meter', status: 'not enabled' } }
        : { plugins: [] }) as never)

    renderPlugins({ agentControls: true, profile: 'workbot' })

    const card = screen.getByRole('switch', { name: 'Meter' })
    expect(card.getAttribute('aria-checked')).toBe('true')
    card.click()

    await waitFor(() =>
      expect(requestGateway).toHaveBeenCalledWith(
        'plugins.manage',
        expect.objectContaining({ action: 'toggle', key: 'meter', enable: false })
      )
    )
    expect($pluginDecisions.get()['meter-ui']).toBeUndefined()
    requestGateway.mockImplementation(async () => ({ plugins: [] }))
    $pluginDecisions.set({})
  })

  it('leaves a desktop half the user switched off alone when its agent half is turned on', async () => {
    $pluginDecisions.set({ 'meter-ui': false })
    publishPlugin(
      { id: 'meter-ui', name: 'Meter', kind: 'disk', status: 'disabled', packageName: 'meter' },
      { activate: () => patchPlugin('meter-ui', { status: 'loaded' }), deactivate: () => undefined }
    )
    $agentPlugins.set([
      { description: '', key: 'meter', name: 'meter', source: 'git', status: 'not enabled', version: '1' }
    ])
    requestGateway.mockImplementation((async (_method: string, params?: { action?: string }) =>
      params?.action === 'toggle'
        ? { ok: true, plugin: { key: 'meter', name: 'meter', status: 'enabled' } }
        : { plugins: [] }) as never)

    renderPlugins({ profile: null })

    screen.getByRole('switch', { name: 'Agent: Meter' }).click()

    await waitFor(() =>
      expect(requestGateway).toHaveBeenCalledWith('plugins.manage', expect.objectContaining({ action: 'toggle' }))
    )
    expect($pluginDecisions.get()['meter-ui']).toBe(false)
    expect(screen.getByRole('switch', { name: 'Desktop: Meter' }).getAttribute('aria-checked')).toBe('false')
    requestGateway.mockImplementation(async () => ({ plugins: [] }))
    $pluginDecisions.set({})
  })

  it('renders keyless rows read-only (no name-addressed toggle RPC)', () => {
    // Name-addressed toggles flip every same-named plugin across category
    // dirs — pre-contract-v6 rows must never reach the RPC.
    $agentPlugins.set([
      {
        description: 'Returned by a pre-key backend',
        name: 'Legacy plugin',
        source: 'user',
        status: 'disabled',
        version: '0.20.0'
      }
    ])

    renderPlugins({ profile: null })

    const toggle = screen.getByRole('switch', { name: 'Agent: Legacy plugin' })

    expect(toggle.hasAttribute('disabled') || toggle.getAttribute('aria-disabled') === 'true').toBe(true)

    toggle.click()

    expect(requestGateway).not.toHaveBeenCalledWith('plugins.manage', expect.objectContaining({ action: 'toggle' }))
  })

  it('appends the selected subdir for multi-plugin repos without changing the catalog pin', async () => {
    const entry = {
      ...weatherEntry,
      name: 'nested-plugin',
      repo: 'https://github.com/example/plugins-monorepo',
      subdir: 'packages/nested-plugin'
    }

    seedCatalog([entry])
    renderPlugins({ profile: null })

    await selectCatalogEntry(entry.name)
    fireEvent.click(screen.getByRole('button', { name: `Install ${entry.name}` }))

    expect($pluginInstallRequest.get()).toMatchObject({
      catalogName: entry.name,
      repo: `${entry.repo}#${entry.subdir}`,
      profile: null,
      sha: entry.sha
    })
  })

  it.each([false, true])(
    'the Desktop Kanban switch turns the agent’s kanban tools on with the panel (redesigned=%s)',
    async redesigned => {
      $shellChoice.set(redesigned)
      const status = 'disabled'
      $pluginDecisions.set({})
      publishPlugin(
        { id: 'kanban', name: 'Kanban', kind: 'bundled', status },
        { activate: () => patchPlugin('kanban', { status: 'loaded' }), deactivate: () => undefined }
      )

      try {
        renderPlugins({ agentControls: false, profile: 'workbot', scopeLabel: 'workbot' })
        fireEvent.click(screen.getByRole('switch', { name: 'Desktop: Kanban' }))
        await waitFor(() => expect($pluginDecisions.get().kanban).toBe(status === 'disabled'))
        expect(setToolsetEnabled).toHaveBeenCalledWith('kanban', true, 'workbot')
        expect(getToolsets).not.toHaveBeenCalled()
      } finally {
        dropPlugin('kanban')
        $pluginDecisions.set({})
      }
    }
  )

  it('leaves toolsets alone for desktop plugins with no agent toolset', () => {
    $pluginRecords.set({
      media: { id: 'media', name: 'Media Studio', kind: 'disk', status: 'loaded' }
    })

    renderPlugins({ profile: 'workbot', scopeLabel: 'workbot' })

    screen.getByRole('switch', { name: 'Desktop: Media Studio' }).click()

    expect(setToolsetEnabled).not.toHaveBeenCalled()
  })
})

describe('PluginsTab catalog UX', () => {
  it('requires widening consent before retrying an update, and leaves a declined update untouched', async () => {
    $agentPlugins.set([
      {
        name: 'demo-weather',
        key: 'demo-weather',
        description: '',
        source: 'git',
        status: 'enabled',
        version: '1',
        catalog_sha: 'b'.repeat(40),
        update_available: true
      }
    ])
    requestGateway.mockImplementation(async (_method, params) => {
      if (params?.action !== 'update') {
        return { plugins: $agentPlugins.get() }
      }

      return params.accept_capabilities
        ? { ok: true, unchanged: false }
        : { consent_required: true, sha: 'b'.repeat(40), delta_lines: ['Tools: weather-alerts'] }
    })
    await act(async () => {
      renderPlugins({ profile: 'workbot' })
    })
    fireEvent.click(screen.getByRole('button', { name: `Update to ${'b'.repeat(8)}` }))
    await waitFor(() => expect($confirmRequest.get()?.description).toContain('Tools: weather-alerts'))
    expect($confirmRequest.get()?.title).toBe('demo-weather asks for more')
    await act(async () => {
      settleConfirm(false)
    })
    expect(requestGateway).not.toHaveBeenCalledWith(
      'plugins.manage',
      expect.objectContaining({ accept_capabilities: true })
    )
    expect(screen.getByRole('button', { name: `Update to ${'b'.repeat(8)}` })).toBeTruthy()

    fireEvent.click(screen.getByRole('button', { name: `Update to ${'b'.repeat(8)}` }))
    await waitFor(() => expect($confirmRequest.get()).not.toBeNull())
    await act(async () => {
      settleConfirm(true)
    })
    expect(requestGateway).toHaveBeenCalledWith(
      'plugins.manage',
      { action: 'update', name: 'demo-weather', profile: 'workbot', accept_capabilities: true },
      expect.any(Number)
    )
  })

  it('fetches the catalog once, retaining parent search across selection and filters', async () => {
    queryClient.clear()

    const fetchCatalog = vi.fn().mockResolvedValue({
      ok: true,
      json: async () => [
        weatherEntry,
        { ...weatherEntry, name: 'garden-plugin', category: 'garden', description: 'Garden planning' }
      ]
    })

    vi.stubGlobal('fetch', fetchCatalog)
    await act(async () => {
      renderPlugins({ profile: null })
    })

    await selectCatalogEntry('garden-plugin')

    const search = screen.getByRole<HTMLInputElement>('textbox', { name: 'Search plugins' })

    fireEvent.change(search, { target: { value: 'weather' } })
    expect(await screen.findByRole('heading', { name: weatherEntry.name })).toBeTruthy()
    expect(screen.queryByRole('button', { name: 'garden-plugin' })).toBeNull()
    fireEvent.click(screen.getByRole('button', { name: /^Filters/ }))
    fireEvent.click(await screen.findByRole('button', { name: 'Installed', pressed: false }))
    expect(screen.queryByRole('heading', { name: weatherEntry.name })).toBeNull()
    expect(search.value).toBe('weather')
    fireEvent.click(screen.getAllByRole('button', { name: 'Clear filters' })[0])
    expect(search.value).toBe('')
    await selectCatalogEntry('garden-plugin')

    expect(fetchCatalog).toHaveBeenCalledTimes(1)
    expect(fetchCatalog.mock.calls[0][0]).toMatch(/\/docs\/api\/plugins\.json$/)
    expect(fetchCatalog.mock.calls[0][1]).toMatchObject({ credentials: 'omit' })
    expect($pluginInstallRequest.get()).toBeNull()
  })

  it('retries a failed catalog only when asked, not on tab bounce', async () => {
    queryClient.clear()

    const fetchCatalog = vi
      .fn()
      .mockResolvedValueOnce({ ok: false, status: 503 })
      .mockResolvedValue({ ok: true, json: async () => [weatherEntry] })

    vi.stubGlobal('fetch', fetchCatalog)
    const view = renderPlugins({ profile: null })

    expect(await screen.findByText('Catalog HTTP 503')).toBeTruthy()
    expect(fetchCatalog).toHaveBeenCalledTimes(1)
    view.unmount()
    await act(async () => {
      renderPlugins({ profile: null })
    })
    expect(fetchCatalog).toHaveBeenCalledTimes(1)
    expect(screen.getByText('Catalog HTTP 503')).toBeTruthy()
    fireEvent.click(screen.getByRole('button', { name: 'Try again' }))

    expect(await screen.findByRole('heading', { name: weatherEntry.name })).toBeTruthy()
    expect(fetchCatalog).toHaveBeenCalledTimes(2)
  })

  it('hides an installed default and its feed card but offers it again after removal', async () => {
    seedCatalog([weatherEntry, { ...weatherEntry, name: 'other-plugin', repo: 'https://github.com/example/other-plugin' }])
    $agentPlugins.set([
      {
        catalog_default: true,
        catalog_name: weatherEntry.name,
        description: '',
        key: 'local-weather',
        name: 'local-weather',
        source: 'git',
        status: 'disabled',
        version: '1.0.0'
      }
    ])
    renderPlugins({ profile: null })
    expect(await screen.findByRole('heading', { name: 'other-plugin' })).toBeTruthy()
    expect(screen.queryByText(weatherEntry.name)).toBeNull()
    expect(screen.queryByText('local-weather')).toBeNull()

    act(() => $agentPlugins.set([]))
    expect((await screen.findAllByRole('button', { name: weatherEntry.name })).length).toBeGreaterThan(0)
  })

  it('shows an Update chip when the catalog pin moved past the installed SHA', () => {
    $agentPlugins.set([
      {
        catalog_name: 'demo-weather',
        catalog_sha: 'b'.repeat(40),
        catalog_tier: 'community',
        description: '',
        installed_sha: 'a'.repeat(40),
        key: 'demo-weather',
        name: 'demo-weather',
        source: 'git',
        status: 'enabled',
        update_available: true,
        version: '1.0.0'
      }
    ])

    renderPlugins({ profile: null })

    expect(screen.getByRole('button', { name: `Update to ${'b'.repeat(8)}` })).toBeTruthy()
  })

  it('re-pins through plugins.manage update when the chip is clicked', async () => {
    $agentPlugins.set([
      {
        catalog_name: 'demo-weather',
        catalog_sha: 'b'.repeat(40),
        catalog_tier: 'community',
        description: '',
        installed_sha: 'a'.repeat(40),
        key: 'demo-weather',
        name: 'demo-weather',
        source: 'git',
        status: 'enabled',
        update_available: true,
        version: '1.0.0'
      }
    ])
    requestGateway.mockResolvedValue({ ok: true, unchanged: false, plugins: [] } as never)

    renderPlugins({ profile: 'workbot' })

    screen.getByRole('button', { name: `Update to ${'b'.repeat(8)}` }).click()

    await waitFor(() =>
      expect(requestGateway).toHaveBeenCalledWith(
        'plugins.manage',
        expect.objectContaining({ action: 'update', name: 'demo-weather', profile: 'workbot' }),
        expect.any(Number)
      )
    )
  })

  it('uninstalls through plugins.manage remove only after the confirm dialog is accepted', async () => {
    $agentPlugins.set([
      {
        description: '',
        key: 'demo-weather',
        name: 'demo-weather',
        source: 'git',
        status: 'enabled',
        version: '1.0.0'
      }
    ])
    requestGateway.mockImplementation(async (_method, params) =>
      params?.action === 'remove' ? { ok: true, name: 'demo-weather' } : { plugins: $agentPlugins.get() }
    )

    renderPlugins({ profile: 'workbot' })

    screen.getByRole('button', { name: 'Uninstall: demo-weather' }).click()

    // The click only asks; nothing is deleted until the destructive confirm is answered.
    await waitFor(() => expect($confirmRequest.get()?.title).toContain('demo-weather'))
    expect(screen.getByRole('row', { name: /^demo-weather/ })).toBeTruthy()
    expect(requestGateway).not.toHaveBeenCalledWith('plugins.manage', expect.objectContaining({ action: 'remove' }))

    settleConfirm(true)

    await waitFor(() =>
      expect(requestGateway).toHaveBeenCalledWith(
        'plugins.manage',
        expect.objectContaining({ action: 'remove', name: 'demo-weather', profile: 'workbot' })
      )
    )
    await waitFor(() => expect(screen.queryByText('demo-weather')).toBeNull())
  })

  describe('an agent’s own Plugins page (installed only)', () => {
    const agentPage = (props: Partial<ComponentProps<typeof PluginsTab>> = {}) =>
      render(
        <QueryClientProvider client={queryClient}>
          <MemoryRouter>
            <PluginsHarness agentControls agentLayout installedOnly profile="workbot" {...props} />
          </MemoryRouter>
        </QueryClientProvider>
      )

    const installed = (source: string) => ({
      description: '',
      key: 'demo-weather',
      name: 'demo-weather',
      source,
      status: 'enabled' as const,
      version: '1.0.0'
    })

    /** Open a row's trailing ⋯ menu and return its destructive Uninstall item. */
    const openRowMenu = async (name: string) => {
      const trigger = screen.getAllByRole('button', { name: `Show more: ${name}` }).at(-1)!
      fireEvent.pointerDown(trigger, { button: 0, pointerType: 'mouse' })
      fireEvent.pointerUp(trigger, { button: 0, pointerType: 'mouse' })
      fireEvent.click(trigger)

      return screen.findByRole('menuitem', { name: TRANSLATIONS.en.skills.plugins.uninstall })
    }

    beforeEach(() => {
      $shellChoice.set(true)
      $agentPluginsProfile.set('workbot')
      $agentPluginsOwnerKey.set(undefined)
      queryClient.clear()
    })

    it('lists what the agent has and nothing from the library, without asking for the library', async () => {
      const fetchCatalog = vi.fn().mockResolvedValue({ ok: true, json: async () => [weatherEntry] })
      vi.stubGlobal('fetch', fetchCatalog)
      // Another page may already hold the library: it is still not this page's to show.
      seedCatalog()
      $agentPlugins.set([{ ...installed('git'), catalog_default: true, catalog_name: weatherEntry.name }])
      requestGateway.mockImplementation(async () => ({ plugins: $agentPlugins.get() }))

      await act(async () => {
        agentPage()
      })

      expect(await screen.findByText('demo-weather')).toBeTruthy()
      expect(screen.queryByText('weather-plugin')).toBeNull()
      expect(fetchCatalog).not.toHaveBeenCalled()
      expect(screen.queryByRole('button', { name: TRANSLATIONS.en.settings.plugins.installModal.installFromGit })).toBeNull()
      expect(screen.getByRole('link', { name: 'Browse the plugin catalog' }).getAttribute('href')).toBe(
        '/capabilities?tab=plugins'
      )
    })

    it('uninstalls from the row, for that agent, only after the confirm is accepted', async () => {
      $agentPlugins.set([installed('git')])
      requestGateway.mockImplementation(async (_method, params) =>
        params?.action === 'remove' ? { ok: true, name: 'demo-weather' } : { plugins: $agentPlugins.get() }
      )

      await act(async () => {
        agentPage()
      })
      ;(await openRowMenu('demo-weather')).click()

      await waitFor(() => expect($confirmRequest.get()?.title).toContain('demo-weather'))
      expect(requestGateway).not.toHaveBeenCalledWith('plugins.manage', expect.objectContaining({ action: 'remove' }))

      settleConfirm(true)

      await waitFor(() =>
        expect(requestGateway).toHaveBeenCalledWith(
          'plugins.manage',
          expect.objectContaining({ action: 'remove', name: 'demo-weather', profile: 'workbot' })
        )
      )
    })

    it('offers no uninstall for a plugin the backend cannot remove, and still its switch', async () => {
      $agentPlugins.set([installed('entrypoint')])
      requestGateway.mockImplementation(async () => ({ plugins: $agentPlugins.get() }))

      await act(async () => {
        agentPage()
      })

      expect(await screen.findByRole('switch', { name: 'demo-weather' })).toBeTruthy()
      expect(screen.queryByRole('button', { name: 'Show more: demo-weather' })).toBeNull()
    })

    const forOwner = (owner: { connectionId: string; profile: string }) =>
      render(
        <QueryClientProvider client={queryClient}>
          <MemoryRouter>
            <SettingsOwnerContext.Provider value={owner}>
              <PluginsHarness agentControls agentLayout installedOnly profile={owner} />
            </SettingsOwnerContext.Provider>
          </MemoryRouter>
        </QueryClientProvider>
      )

    it('browses the library for this agent, not whichever one is active', async () => {
      await act(async () => {
        forOwner({ connectionId: 'local', profile: 'workbot' })
      })

      expect((await screen.findByRole('link', { name: 'Browse the plugin catalog' })).getAttribute('href')).toBe(
        '/capabilities?tab=plugins&agentProfile=workbot&connection=local'
      )
      // An installed list advertises nothing above itself.
      expect(screen.queryByText('Extend Hermes with plugins')).toBeNull()
    })

    it('keeps Install from Git for an agent on another machine, which the Capabilities page cannot reach', async () => {
      const git = TRANSLATIONS.en.settings.plugins.installModal.installFromGit

      await act(async () => {
        forOwner({ connectionId: 'homelab', profile: 'workbot' })
      })

      expect(await screen.findByRole('button', { name: git })).toBeTruthy()
    })

    it('does not show the library\'s failure: it never asked for the library', async () => {
      queryClient.setQueryData(['public-catalog', 'plugins'], undefined)
      await queryClient
        .fetchQuery({ queryKey: ['public-catalog', 'plugins'], queryFn: () => Promise.reject(new Error('catalog down')), retry: false })
        .catch(() => undefined)
      $agentPlugins.set([])
      requestGateway.mockImplementation(async () => ({ plugins: [] }))

      await act(async () => {
        agentPage()
      })

      expect(await screen.findByText(TRANSLATIONS.en.skills.plugins.emptyAll)).toBeTruthy()
      expect(screen.queryByText('catalog down')).toBeNull()
    })

    it('offers no Browse for an agent on another machine: the library page cannot reach it', async () => {
      await act(async () => {
        forOwner({ connectionId: 'homelab', profile: 'workbot' })
      })

      await screen.findByRole('button', { name: TRANSLATIONS.en.settings.plugins.installModal.installFromGit })
      expect(screen.queryByRole('link', { name: 'Browse the plugin catalog' })).toBeNull()
    })

    it('holds its place while the installed list loads, instead of saying nothing was found', async () => {
      $agentPlugins.set([])
      $agentPluginsStatus.set('loading')
      requestGateway.mockImplementation(() => new Promise(() => {}))

      await act(async () => {
        agentPage()
      })

      expect(document.querySelector('[data-capability-skeleton]')).not.toBeNull()
      expect(screen.queryByText(TRANSLATIONS.en.catalog.noResults)).toBeNull()
      expect(screen.queryByText(TRANSLATIONS.en.skills.plugins.emptyAll)).toBeNull()
    })

    it('a list that failed to load shows its error, not a skeleton that never ends', async () => {
      $agentPlugins.set([])
      $agentPluginsStatus.set('loading')
      requestGateway.mockImplementation(() => new Promise(() => {}))

      await act(async () => {
        agentPage()
      })
      expect(document.querySelector('[data-capability-skeleton]')).not.toBeNull()

      act(() => $agentPluginsStatus.set('error'))

      expect(document.querySelector('[data-capability-skeleton]')).toBeNull()
    })

    it('splits the app’s desktop plugins into Runs in the app, beside the agent’s own plugins', async () => {
      $agentPlugins.set([
        { description: '', key: 'demo-agent', name: 'demo-agent', source: 'user', status: 'enabled', version: '1' }
      ])
      $pluginRecords.set({
        'accent-picker': { id: 'accent-picker', kind: 'disk', name: 'Accent Picker', status: 'loaded' },
        kanban: { id: 'kanban', kind: 'bundled', name: 'Kanban', status: 'disabled' },
        radio: { id: 'radio', kind: 'bundled', name: 'Radio', status: 'disabled' }
      })

      await act(async () => {
        forOwner({ connectionId: 'homelab', profile: 'workbot' })
      })

      expect(await screen.findByText('On this agent')).toBeTruthy()
      expect(await screen.findByText('Runs in the app')).toBeTruthy()
      expect(await screen.findByRole('button', { name: 'demo-agent' })).toBeTruthy()
      expect(await screen.findByRole('button', { name: 'Kanban' })).toBeTruthy()
      expect(screen.getByRole('button', { name: 'Radio' })).toBeTruthy()
      // A user-installed desktop plugin shares the app-wide section — and its switch.
      expect(screen.getByRole('button', { name: 'Accent Picker' })).toBeTruthy()
      expect(screen.getByRole('switch', { name: 'Accent Picker' })).toBeTruthy()
      // No Uninstall on the bundled rows; the disk plugin keeps its own behind ⋯.
      expect(screen.queryByRole('button', { name: 'Show more: Kanban' })).toBeNull()
      expect(screen.queryByRole('button', { name: 'Show more: Radio' })).toBeNull()
      expect(screen.getByRole('button', { name: 'Show more: Accent Picker' })).toBeTruthy()
      expect(screen.queryByRole('button', { name: 'Uninstall: Accent Picker' })).toBeNull()
    })

    it('turns a bundled plugin on for this window and its toolset on THIS agent’s backend', async () => {
      $pluginDecisions.set({})
      publishPlugin(
        { id: 'kanban', kind: 'bundled', name: 'Kanban', status: 'disabled' },
        { activate: () => patchPlugin('kanban', { status: 'loaded' }), deactivate: () => patchPlugin('kanban', { status: 'disabled' }) }
      )

      try {
        await act(async () => {
          forOwner({ connectionId: 'homelab', profile: 'workbot' })
        })
        fireEvent.click(await screen.findByRole('switch', { name: 'Kanban' }))

        await waitFor(() => expect($pluginDecisions.get().kanban).toBe(true))
        // The coupled toolset is written on the agent's own machine, not the active one.
        expect(setToolsetEnabled).toHaveBeenCalledWith('kanban', true, {
          connectionId: 'homelab',
          profile: 'workbot'
        })
        expect(getToolsets).not.toHaveBeenCalled()
      } finally {
        dropPlugin('kanban')
        $pluginDecisions.set({})
      }
    })

    it('turns a bundled plugin off again for this window and its toolset', async () => {
      $pluginDecisions.set({ kanban: true })
      publishPlugin(
        { id: 'kanban', kind: 'bundled', name: 'Kanban', status: 'loaded' },
        { activate: () => patchPlugin('kanban', { status: 'loaded' }), deactivate: () => patchPlugin('kanban', { status: 'disabled' }) }
      )

      try {
        await act(async () => {
          forOwner({ connectionId: 'homelab', profile: 'workbot' })
        })
        fireEvent.click(await screen.findByRole('switch', { name: 'Kanban' }))

        await waitFor(() => expect($pluginDecisions.get().kanban).toBe(false))
        expect(setToolsetEnabled).toHaveBeenCalledWith('kanban', false, {
          connectionId: 'homelab',
          profile: 'workbot'
        })
      } finally {
        dropPlugin('kanban')
        $pluginDecisions.set({})
      }
    })

    it('turns a user-installed desktop plugin on for the app without touching a toolset', async () => {
      $pluginDecisions.set({})
      publishPlugin(
        {
          file: '/home/u/desktop-plugins/accent-picker/plugin.js',
          id: 'accent-picker',
          kind: 'disk',
          name: 'Accent Picker',
          status: 'disabled'
        },
        {
          activate: () => patchPlugin('accent-picker', { status: 'loaded' }),
          deactivate: () => patchPlugin('accent-picker', { status: 'disabled' })
        }
      )

      try {
        await act(async () => {
          forOwner({ connectionId: 'homelab', profile: 'workbot' })
        })
        fireEvent.click(await screen.findByRole('switch', { name: 'Accent Picker' }))

        await waitFor(() => expect($pluginDecisions.get()['accent-picker']).toBe(true))
        // A standalone desktop plugin has no agent-side toolset to write.
        expect(setToolsetEnabled).not.toHaveBeenCalled()
      } finally {
        dropPlugin('accent-picker')
        $pluginDecisions.set({})
      }
    })

    it('uninstalls a standalone desktop plugin from the agent page through its own action', async () => {
      $pluginRecords.set({
        'accent-picker': {
          file: '/home/u/.hermes/desktop-plugins/accent-picker/plugin.js',
          id: 'accent-picker',
          kind: 'disk',
          name: 'Accent Picker',
          status: 'loaded'
        }
      })

      await act(async () => {
        forOwner({ connectionId: 'homelab', profile: 'workbot' })
      })
      ;(await openRowMenu('Accent Picker')).click()

      await waitFor(() => expect($confirmRequest.get()?.title).toContain('Accent Picker'))
      expect(uninstallDiskPlugin).not.toHaveBeenCalled()

      settleConfirm(true)

      await waitFor(() => expect(uninstallDiskPlugin).toHaveBeenCalledWith('accent-picker'))
    })

    it('offers no Uninstall on a bundled desktop plugin', async () => {
      $pluginRecords.set({
        kanban: { id: 'kanban', kind: 'bundled', name: 'Kanban', status: 'disabled' },
        'hermes-bots': { id: 'hermes-bots', kind: 'bundled', name: 'Bot Mode', status: 'loaded' }
      })

      await act(async () => {
        forOwner({ connectionId: 'homelab', profile: 'workbot' })
      })

      expect(await screen.findByRole('button', { name: 'Kanban' })).toBeTruthy()
      expect(screen.getByRole('button', { name: 'Bot Mode' })).toBeTruthy()
      expect(screen.queryByRole('button', { name: /^Show more:/ })).toBeNull()
    })

    it('a dialog that embeds the agent layout keeps the library and Install from Git', async () => {
      seedCatalog()
      $agentPlugins.set([])
      requestGateway.mockImplementation(async () => ({ plugins: [] }))

      await act(async () => {
        render(
          <QueryClientProvider client={queryClient}>
            <MemoryRouter>
              <PluginsHarness agentControls agentLayout profile="workbot" />
            </MemoryRouter>
          </QueryClientProvider>
        )
      })

      expect(await screen.findByText('weather-plugin')).toBeTruthy()
      expect(screen.getByRole('button', { name: TRANSLATIONS.en.settings.plugins.installModal.installFromGit })).toBeTruthy()
    })

    it('says so in a line when nothing is installed', async () => {
      $agentPlugins.set([])
      requestGateway.mockImplementation(async () => ({ plugins: [] }))

      await act(async () => {
        agentPage()
      })

      expect(await screen.findByText(TRANSLATIONS.en.skills.plugins.emptyAll)).toBeTruthy()
      expect(screen.getByRole('link', { name: 'Browse the plugin catalog' })).toBeTruthy()
    })

    it('shows only the error when the installed list fails, never an empty state under it', async () => {
      $agentPluginsProfile.set('error-bot')
      $agentPlugins.set([])
      $agentPluginsStatus.set('loading')
      requestGateway.mockImplementation(async (_method, params) => {
        if (params?.action === 'list') {
          throw new Error('scan failed')
        }

        return {}
      })

      await act(async () => {
        agentPage({ profile: 'error-bot' })
      })

      expect(await screen.findByText(TRANSLATIONS.en.skills.plugins.loadFailed)).toBeTruthy()
      expect(screen.getByText('scan failed')).toBeTruthy()
      expect(screen.queryByText(TRANSLATIONS.en.skills.plugins.emptyAll)).toBeNull()
    })

    it('checks for updates on demand, refreshes the list, and updates a row that has one', async () => {
      const updated = {
        ...installed('git'),
        catalog_name: 'demo-weather',
        catalog_version: '1.2.0',
        update_available: true
      }

      $agentPluginsProfile.set('update-bot')
      $agentPlugins.set([installed('git')])
      requestGateway.mockImplementation(async (_method, params) => {
        if (params?.action === 'check') {
          return {
            check_results: [{ name: 'demo-weather', class: 'git', update_available: true }],
            plugins: [updated]
          }
        }

        return params?.action === 'update' ? { ok: true, unchanged: false } : { plugins: $agentPlugins.get() }
      })

      await act(async () => {
        agentPage({ profile: 'update-bot' })
      })

      fireEvent.click(await screen.findByRole('button', { name: TRANSLATIONS.en.skills.plugins.checkForUpdates }))

      await waitFor(() =>
        expect(requestGateway).toHaveBeenCalledWith(
          'plugins.manage',
          expect.objectContaining({ action: 'check', profile: 'update-bot' }),
          expect.any(Number)
        )
      )

      // The check's refreshed list lands, and the row it found behind offers Update beside Uninstall.
      ;(await screen.findByRole('button', { name: 'Update to 1.2.0' })).click()

      await waitFor(() =>
        expect(requestGateway).toHaveBeenCalledWith(
          'plugins.manage',
          expect.objectContaining({ action: 'update', name: 'demo-weather', profile: 'update-bot' }),
          expect.any(Number)
        )
      )
      await waitFor(() => expect($agentPluginBusy.get()).toBeNull())
    })
  })

  it('keeps the check and inline row update off the classic header, which keeps its detail-pane update', () => {
    $agentPlugins.set([
      {
        catalog_name: 'demo-weather',
        catalog_version: '1.2.0',
        description: '',
        key: 'demo-weather',
        name: 'demo-weather',
        source: 'git',
        status: 'enabled',
        update_available: true,
        version: '1.0.0'
      }
    ])

    renderPlugins({ profile: 'workbot' })

    expect(screen.queryByRole('button', { name: TRANSLATIONS.en.skills.plugins.checkForUpdates })).toBeNull()
    // Only the detail pane's own Update remains: the inline row action is the agent page's.
    expect(screen.getAllByRole('button', { name: 'Update to 1.2.0' })).toHaveLength(1)
  })

  it('keeps Install from Git on the Capabilities page', async () => {
    await act(async () => {
      renderPlugins({ profile: 'workbot' })
    })

    expect(screen.getByRole('button', { name: TRANSLATIONS.en.settings.plugins.installModal.installFromGit })).toBeTruthy()
  })

  it('uninstalls a standalone desktop plugin through Electron only after the confirm dialog is accepted', async () => {
    $pluginRecords.set({
      clock: { id: 'clock', name: 'Clock', kind: 'disk', status: 'loaded', file: '/h/desktop-plugins/clock/plugin.js' }
    })
    uninstallDiskPlugin.mockClear()

    renderPlugins({ profile: null })

    screen.getByRole('button', { name: 'Uninstall: Clock' }).click()

    await waitFor(() => expect($confirmRequest.get()?.title).toContain('Clock'))
    expect(uninstallDiskPlugin).not.toHaveBeenCalled()

    settleConfirm(true)

    await waitFor(() => expect(uninstallDiskPlugin).toHaveBeenCalledWith('clock'))
    // Nothing goes over the gateway: this half lives in this app, not the profile.
    expect(requestGateway).not.toHaveBeenCalledWith('plugins.manage', expect.objectContaining({ action: 'remove' }))
  })

  it('offers no desktop Uninstall for a bundled plugin or a unified package half', () => {
    $pluginRecords.set({
      bots: { id: 'bots', name: 'Bot Mode', kind: 'bundled', status: 'loaded' },
      media: { id: 'media', name: 'Media Studio', kind: 'disk', status: 'loaded', packageName: 'hermes-media-studio' }
    })

    renderPlugins({ profile: null })

    fireEvent.click(screen.getByRole('button', { name: /^Bot Mode/ }))
    expect(screen.queryByRole('button', { name: /^Uninstall:/ })).toBeNull()
    fireEvent.click(screen.getByRole('button', { name: /^Media Studio/ }))
    expect(screen.queryByRole('button', { name: /^Uninstall:/ })).toBeNull()
  })

  it('offers no Uninstall for a pip-installed (entrypoint) agent plugin', () => {
    $agentPlugins.set([
      { description: '', key: 'demo-tool', name: 'demo-tool', source: 'entrypoint', status: 'enabled', version: '' }
    ])

    renderPlugins({ profile: null })

    expect(screen.getByRole('row', { name: /^demo-tool/ })).toBeTruthy()
    expect(screen.queryByRole('button', { name: 'Uninstall: demo-tool' })).toBeNull()
  })

  it('toggles an installed catalog card on and off in place instead of reinstalling or uninstalling it', async () => {
    $catalogCardView.set(true)
    $agentPlugins.set([
      {
        catalog_name: 'demo-weather',
        description: '',
        installed_sha: 'a'.repeat(40),
        key: 'demo-weather',
        name: 'demo-weather',
        source: 'git',
        status: 'enabled',
        version: '1.0.0'
      }
    ])
    requestGateway.mockImplementation(async (_method, params) =>
      params?.action === 'toggle'
        ? { ok: true, plugin: { key: 'demo-weather', name: 'demo-weather', status: 'disabled' } }
        : { plugins: $agentPlugins.get() }
    )
    seedCatalog([{ ...weatherEntry, name: 'demo-weather' }])
    await act(async () => {
      renderPlugins({ profile: 'workbot' })
    })

    const card = screen
      .getAllByRole('article')
      .find(article => within(article).queryByRole('button', { name: 'demo-weather' }))!

    const toggle = within(card).getByRole('switch', { name: 'demo-weather' })
    expect(toggle.getAttribute('aria-checked')).toBe('true')
    fireEvent.click(toggle)

    await waitFor(() =>
      expect(requestGateway).toHaveBeenCalledWith(
        'plugins.manage',
        expect.objectContaining({ action: 'toggle', key: 'demo-weather', enable: false, profile: 'workbot' })
      )
    )
    expect($confirmRequest.get()).toBeNull()
    expect($pluginInstallRequest.get()).toBeNull()
    expect(requestGateway).not.toHaveBeenCalledWith('plugins.manage', expect.objectContaining({ action: 'remove' }))
  })

  it('offers Check for updates in the Capabilities menu beside Update all', async () => {
    const p = TRANSLATIONS.en.skills.plugins
    renderPlugins({ profile: 'workbot' })

    fireEvent.pointerDown(screen.getByRole('button', { name: p.pluginOptions }), {
      button: 0,
      ctrlKey: false,
      pointerType: 'mouse'
    })

    expect(await screen.findByRole('menuitem', { name: p.checkForUpdates })).toBeTruthy()
    expect(screen.getByRole('menuitem', { name: p.updateAll })).toBeTruthy()

    await act(async () => fireEvent.click(screen.getByRole('menuitem', { name: p.checkForUpdates })))

    await waitFor(() =>
      expect(requestGateway).toHaveBeenCalledWith(
        'plugins.manage',
        expect.objectContaining({ action: 'check', profile: 'workbot' }),
        expect.any(Number)
      )
    )
    expect($notifications.get().some(n => n.message === p.updateAllNone)).toBe(true)
  })

  it('offers Update on an installed market card when its catalog pin moved', async () => {
    $catalogCardView.set(true)
    $agentPlugins.set([
      {
        catalog_name: 'demo-weather',
        catalog_sha: 'b'.repeat(40),
        catalog_tier: 'community',
        catalog_version: '1.2.0',
        description: '',
        installed_sha: 'a'.repeat(40),
        key: 'demo-weather',
        name: 'demo-weather',
        pinned_sha: 'a'.repeat(40),
        source: 'git',
        status: 'enabled',
        update_available: true,
        version: '1.0.0'
      }
    ])
    requestGateway.mockImplementation(async (_method, params) =>
      params?.action === 'update' ? { ok: true, unchanged: false } : { plugins: $agentPlugins.get() }
    )
    seedCatalog([{ ...weatherEntry, name: 'demo-weather' }])

    await act(async () => {
      renderPlugins({ profile: 'workbot' })
    })

    const card = screen
      .getAllByRole('article')
      .find(article => within(article).queryByRole('switch', { name: 'demo-weather' }))!

    const update = within(card).getByRole('button', { name: 'Update to 1.2.0' })
    // Cards stay compact: the short label, a no-wrap button, and one flex group with the switch.
    expect(update.textContent).toBe(TRANSLATIONS.en.common.update)
    expect(update.className).toContain('whitespace-nowrap')
    const controls = update.parentElement!
    expect(controls.className).toContain('inline-flex')
    expect(controls.className).toContain('gap-2')
    expect(within(controls).getByRole('switch', { name: 'demo-weather' })).toBeTruthy()

    fireEvent.click(update)

    await waitFor(() =>
      expect(requestGateway).toHaveBeenCalledWith(
        'plugins.manage',
        expect.objectContaining({ action: 'update', name: 'demo-weather', profile: 'workbot' }),
        expect.any(Number)
      )
    )
  })
})

describe('PluginsTab on the redesigned page', () => {
  it('renders cards with no view toggle even when the saved preference is list', async () => {
    $shellChoice.set(true)
    $catalogCardView.set(false)
    seedCatalog([weatherEntry])

    await act(async () => {
      render(
        <QueryClientProvider client={queryClient}>
          <PageSearchShell
            onSearchChange={() => undefined}
            pageTitle="Plugins & skills"
            searchHidden
            searchValue=""
            secondaryAction={<span />}
          >
            <PluginsTab onQueryChange={() => undefined} profile={null} query="" />
          </PageSearchShell>
        </QueryClientProvider>
      )
    })

    expect(screen.getAllByRole('article').length).toBeGreaterThan(0)
    expect(document.querySelector('[data-catalog-list]')).toBeNull()
    expect(screen.queryByRole('button', { name: 'List view' })).toBeNull()
    expect(screen.queryByRole('button', { name: 'Card view' })).toBeNull()

    // Row 1 carries the tabs only; its controls slot stays empty.
    const stickyRow = document.querySelector<HTMLElement>('[data-slot="page-sticky-row"]')!
    expect(stickyRow.querySelector('.portal-page-sticky-controls')?.textContent).toBe('')
    // The stored classic preference is untouched.
    expect($catalogCardView.get()).toBe(false)
  })
})

describe('PluginsTab restart-required state (HADESK-215)', () => {
  function renderScopedPlugins(props: ComponentProps<typeof PluginsTab>) {
    $agentPluginsProfile.set(typeof props.profile === 'string' ? props.profile : (props.profile?.profile ?? null))
    $agentPluginsOwnerKey.set(undefined)

    return render(
      <I18nProvider>
        <QueryClientProvider client={queryClient}>
          <MemoryRouter>
            <PluginsHarness {...props} />
          </MemoryRouter>
        </QueryClientProvider>
      </I18nProvider>
    )
  }

  it.each([
    { label: 'Portal Agent Settings', redesigned: true, agentLayout: true, installedOnly: true, restartBtn: 'Restart Hermes' },
    { label: 'Portal Capabilities cards', redesigned: true, agentLayout: false, installedOnly: false, restartBtn: 'Restart Hermes' },
    { label: 'Classic List detail', redesigned: false, agentLayout: false, installedOnly: false, restartBtn: 'Restart gateway' }
  ])(
    'surfaces restart-required badge and banner in $label, clears on toggle-off, and stays scoped to its profile',
    async ({ redesigned, agentLayout, installedOnly, restartBtn }) => {
      $shellChoice.set(redesigned)
      $catalogCardView.set(redesigned)

      const pluginRow = {
        description: 'Demo plugin',
        key: 'demo-plugin',
        name: 'demo-plugin',
        source: 'git',
        status: 'disabled' as const,
        version: '1.0.0'
      }

      let currentStatus: 'disabled' | 'enabled' = 'disabled'

      requestGateway.mockImplementation(async (_method, params) => {
        if (params?.action === 'toggle') {
          currentStatus = params.enable ? 'enabled' : 'disabled'

          return {
            ok: true,
            unchanged: false,
            restart_required: true,
            gateway_reloaded: false,
            plugin: { ...pluginRow, status: currentStatus }
          }
        }

        return { plugins: [{ ...pluginRow, status: currentStatus }] }
      })

      $agentPlugins.set([pluginRow])

      const rendered = renderScopedPlugins({
        agentControls: redesigned ? agentLayout : true,
        agentLayout,
        installedOnly,
        profile: 'workbot'
      })

      const toggle = await screen.findByRole('switch', { name: 'demo-plugin' })
      expect(screen.queryByText('Restart required')).toBeNull()

      fireEvent.click(toggle)

      await screen.findByText('Restart required')
      const banner = rendered.container.querySelector('[data-slot="plugin-restart-banner"]')
      expect(banner).not.toBeNull()
      expect(within(banner as HTMLElement).getByRole('button', { name: restartBtn })).toBeTruthy()

      if (!redesigned) {
        const inlineNotice = rendered.container.querySelector('[data-slot="plugin-restart-notice"]')
        expect(inlineNotice).not.toBeNull()
        expect(within(inlineNotice as HTMLElement).getByRole('button', { name: restartBtn })).toBeTruthy()
      }

      // A different profile must not inherit workbot's pending-restart state.
      $agentPluginsProfile.set('default')
      $agentPlugins.set([{ ...pluginRow, status: 'enabled' }])
      rendered.rerender(
        <I18nProvider>
          <QueryClientProvider client={queryClient}>
            <MemoryRouter>
              <PluginsHarness
                agentControls={redesigned ? agentLayout : true}
                agentLayout={agentLayout}
                installedOnly={installedOnly}
                profile="default"
              />
            </MemoryRouter>
          </QueryClientProvider>
        </I18nProvider>
      )
      await waitFor(() => expect(screen.queryByText('Restart required')).toBeNull())
      expect(rendered.container.querySelector('[data-slot="plugin-restart-banner"]')).toBeNull()

      // Switch back to workbot: pending-restart state is still shown until off or restarted.
      $agentPluginsProfile.set('workbot')
      $agentPlugins.set([{ ...pluginRow, status: 'enabled' }])
      rendered.rerender(
        <I18nProvider>
          <QueryClientProvider client={queryClient}>
            <MemoryRouter>
              <PluginsHarness
                agentControls={redesigned ? agentLayout : true}
                agentLayout={agentLayout}
                installedOnly={installedOnly}
                profile="workbot"
              />
            </MemoryRouter>
          </QueryClientProvider>
        </I18nProvider>
      )
      await screen.findByText('Restart required')
      expect($notifications.get().some(n => n.kind === 'warning' && n.message.includes('demo-plugin'))).toBe(true)

      // Toggling back OFF clears the pending-restart badge, banner, and warning toast even when the backend returns restart_required: true.
      fireEvent.click(screen.getByRole('switch', { name: 'demo-plugin' }))

      await waitFor(() => expect(screen.queryByText('Restart required')).toBeNull())
      expect(rendered.container.querySelector('[data-slot="plugin-restart-banner"]')).toBeNull()
      expect($notifications.get().some(n => n.message.includes('demo-plugin'))).toBe(false)
    }
  )

  it('stays normal active without a restart badge when restart_required is false or omitted', async () => {
    for (const reply of [
      { ok: true, restart_required: false, gateway_reloaded: true },
      { ok: true }
    ]) {
      cleanup()
      $shellChoice.set(true)
      const pluginRow = {
        description: 'Hot plugin',
        key: 'hot-plugin',
        name: 'hot-plugin',
        source: 'git',
        status: 'disabled' as const,
        version: '1.0.0'
      }
      $agentPlugins.set([pluginRow])
      requestGateway.mockImplementation(async (_method, params) =>
        params?.action === 'toggle'
          ? { ...reply, plugin: { ...pluginRow, status: 'enabled' } }
          : { plugins: [{ ...pluginRow, status: 'disabled' }] }
      )

      const rendered = renderScopedPlugins({ agentLayout: true, installedOnly: true, profile: 'workbot' })

      fireEvent.click(await screen.findByRole('switch', { name: 'hot-plugin' }))

      await waitFor(() =>
        expect(screen.getByRole('switch', { name: 'hot-plugin' }).getAttribute('aria-checked')).toBe('true')
      )
      expect(screen.queryByText('Restart required')).toBeNull()
      expect(rendered.container.querySelector('[data-slot="plugin-restart-banner"]')).toBeNull()
    }
  })

  it('clears stale pending-restart state after a gateway disconnect and reconnect', async () => {
    $shellChoice.set(true)
    const pluginRow = {
      description: 'Demo plugin',
      key: 'demo-plugin',
      name: 'demo-plugin',
      source: 'git',
      status: 'disabled' as const,
      version: '1.0.0'
    }
    $agentPlugins.set([pluginRow])
    let currentStatus: 'disabled' | 'enabled' = 'disabled'
    requestGateway.mockImplementation(async (_method, params) => {
      if (params?.action === 'toggle') {
        currentStatus = params.enable ? 'enabled' : 'disabled'

        return { ok: true, restart_required: true, gateway_reloaded: false, plugin: { ...pluginRow, status: currentStatus } }
      }

      return { plugins: [{ ...pluginRow, status: currentStatus }] }
    })

    const rendered = renderScopedPlugins({ agentLayout: true, installedOnly: true, profile: 'workbot' })

    fireEvent.click(await screen.findByRole('switch', { name: 'demo-plugin' }))
    await screen.findByText('Restart required')

    act(() => {
      $gatewayState.set('closed')
      $gatewayState.set('open')
    })

    await waitFor(() => expect(screen.queryByText('Restart required')).toBeNull())
    expect(rendered.container.querySelector('[data-slot="plugin-restart-banner"]')).toBeNull()
  })

  const demoRow = {
    description: 'Demo plugin',
    key: 'demo-plugin',
    name: 'demo-plugin',
    source: 'git',
    status: 'enabled' as const,
    version: '1.0.0'
  }

  const restartFromBanner = async (container: HTMLElement, label: string) => {
    await waitFor(() => expect(container.querySelector('[data-slot="plugin-restart-banner"]')).not.toBeNull())
    const banner = container.querySelector('[data-slot="plugin-restart-banner"]') as HTMLElement
    fireEvent.click(within(banner).getByRole('button', { name: label }))
  }

  it('restarts the gateway the toggle reached, not the connection a classic scope selector names', async () => {
    $shellChoice.set(false)
    runGatewayRestart.mockClear()
    requestGateway.mockImplementation(async (_method, params) =>
      params?.action === 'toggle'
        ? { ok: true, restart_required: true, plugin: demoRow }
        : { plugins: [{ ...demoRow, status: 'disabled' }] }
    )
    $agentPlugins.set([{ ...demoRow, status: 'disabled' }])

    // No embedded owner: plugins.manage rides the active socket with the profile name only.
    const rendered = renderScopedPlugins({
      agentControls: true,
      profile: { connectionId: 'conn-b', profile: 'workbot' }
    })

    fireEvent.click(await screen.findByRole('switch', { name: 'demo-plugin' }))
    await waitFor(() =>
      expect(requestGateway).toHaveBeenCalledWith(
        'plugins.manage',
        expect.objectContaining({ action: 'toggle', profile: 'workbot' })
      )
    )
    await restartFromBanner(rendered.container, 'Restart gateway')

    expect(runGatewayRestart).toHaveBeenCalledWith('workbot')
  })

  it('badges a package whose agent half waits on a restart while its desktop half stays off (classic)', async () => {
    $shellChoice.set(false)
    $pluginDecisions.set({ 'meter-ui': false })
    publishPlugin(
      { id: 'meter-ui', name: 'Meter', kind: 'disk', status: 'disabled', packageName: 'meter' },
      { activate: () => patchPlugin('meter-ui', { status: 'loaded' }), deactivate: () => undefined }
    )
    const meter = { description: '', key: 'meter', name: 'meter', source: 'git', version: '1' }
    let status: 'enabled' | 'not enabled' = 'not enabled'

    $agentPlugins.set([{ ...meter, status }])
    requestGateway.mockImplementation(async (_method, params) => {
      if (params?.action === 'toggle') {
        status = params.enable ? 'enabled' : 'not enabled'

        return { ok: true, restart_required: true, plugin: { ...meter, status } }
      }

      return { plugins: [{ ...meter, status }] }
    })

    const rendered = renderScopedPlugins({ agentControls: true, profile: null })

    fireEvent.click(await screen.findByRole('switch', { name: 'Agent: Meter' }))

    await waitFor(() => expect(rendered.container.querySelector('[data-slot="plugin-restart-banner"]')).not.toBeNull())
    // The package switch stays off (its desktop half is off by the user's choice); the badge still shows.
    expect(screen.getByRole('switch', { name: 'Meter' }).getAttribute('aria-checked')).toBe('false')
    expect(rendered.container.querySelector('[data-slot="plugin-restart-badge"]')).not.toBeNull()
    $pluginDecisions.set({})
  })

  it('raises no restart toast for a toggle reply that lands after the gateway connection was torn down', async () => {
    $shellChoice.set(true)
    let reply: (value: unknown) => void = () => undefined

    requestGateway.mockImplementation((_method, params) =>
      params?.action === 'toggle'
        ? new Promise(resolve => {
            reply = resolve
          })
        : Promise.resolve({ plugins: [{ ...demoRow, status: 'disabled' }] })
    )
    $agentPlugins.set([{ ...demoRow, status: 'disabled' }])
    renderScopedPlugins({ agentLayout: true, installedOnly: true, profile: 'workbot' })

    fireEvent.click(await screen.findByRole('switch', { name: 'demo-plugin' }))
    await waitFor(() =>
      expect(requestGateway).toHaveBeenCalledWith('plugins.manage', expect.objectContaining({ action: 'toggle' }))
    )

    clearAgentPluginRestartsForConnectionSwitch()
    await act(async () => {
      reply({ ok: true, restart_required: true, plugin: demoRow })
      await new Promise(resolve => setTimeout(resolve, 0))
    })

    expect($agentPluginBusy.get()).toBeNull()
    expect($notifications.get().some(n => n.kind === 'warning')).toBe(false)
    expect(screen.queryByText('Restart required')).toBeNull()
  })

  it('raises no toast from a stale reply when a newer toggle already marked the restart', async () => {
    $shellChoice.set(true)
    let reply: (value: unknown) => void = () => undefined

    requestGateway.mockImplementation((_method, params) =>
      params?.action === 'toggle'
        ? new Promise(resolve => {
            reply = resolve
          })
        : Promise.resolve({ plugins: [{ ...demoRow, status: 'disabled' }] })
    )
    $agentPlugins.set([{ ...demoRow, status: 'disabled' }])
    renderScopedPlugins({ agentLayout: true, installedOnly: true, profile: 'workbot' })

    fireEvent.click(await screen.findByRole('switch', { name: 'demo-plugin' }))
    await waitFor(() =>
      expect(requestGateway).toHaveBeenCalledWith('plugins.manage', expect.objectContaining({ action: 'toggle' }))
    )

    // Reconnected, the same plugin was turned on again and marked; its toast was dismissed.
    clearAgentPluginRestartsForConnectionSwitch()
    const fresh = Object.assign(async () => ({ ok: true, restart_required: true, plugin: demoRow }), {
      ownerKey: undefined
    })
    await toggleAgentPlugin(fresh as unknown as GatewayRequest, 'demo-plugin', true, 'Failed', 'workbot')

    await act(async () => {
      reply({ ok: true, restart_required: true, plugin: demoRow })
      await new Promise(resolve => setTimeout(resolve, 0))
    })

    expect($notifications.get().some(n => n.kind === 'warning')).toBe(false)
    expect(screen.getByText('Restart required')).toBeTruthy()
  })

  it('restarts an embedded agent’s own gateway, on its connection', async () => {
    const owner = { connectionId: 'homelab', profile: 'workbot' }
    const ownerKey = JSON.stringify([owner.connectionId, owner.profile])
    const ownerRequest = Object.assign(
      vi.fn(async () => ({ ok: true, restart_required: true, plugin: demoRow })),
      { ownerKey }
    )

    runGatewayRestart.mockClear()
    await toggleAgentPlugin(ownerRequest as unknown as GatewayRequest, 'demo-plugin', true, 'Failed', 'workbot')
    $agentPlugins.set([demoRow])
    $agentPluginsProfile.set('workbot')
    $agentPluginsOwnerKey.set(ownerKey)

    const rendered = render(
      <I18nProvider>
        <QueryClientProvider client={queryClient}>
          <MemoryRouter>
            <SettingsOwnerContext.Provider value={owner}>
              <PluginsHarness agentControls agentLayout installedOnly profile="workbot" />
            </SettingsOwnerContext.Provider>
          </MemoryRouter>
        </QueryClientProvider>
      </I18nProvider>
    )

    await restartFromBanner(rendered.container, 'Restart Hermes')

    expect(runGatewayRestart).toHaveBeenCalledWith(owner)
  })
})
