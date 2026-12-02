import { QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { type ComponentProps, useState } from 'react'
import { MemoryRouter, useLocation } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $pluginDecisions, $pluginRecords, dropPlugin, patchPlugin, publishPlugin } from '@/contrib/plugins-store'
import { queryClient } from '@/lib/query-client'
import { $agentPlugins, $agentPluginsStatus } from '@/store/agent-plugins'
import { $confirmRequest, settleConfirm } from '@/store/confirm'
import { $notifications } from '@/store/notifications'
import { $pluginInstallRequest, closePluginInstallRequest } from '@/store/plugin-install-request'
import { $connection, $gatewayState } from '@/store/session'

import { PageSearchShell } from '../../page-search-shell'
import { parseCatalog } from '../catalog/catalog-data'
import { $catalogCardView } from '../catalog/store'

import { PluginsTab } from './plugins-tab'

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

const uninstallDiskPlugin = vi.fn(async (_id: string) => ({ ok: true }))
const setEnvVar = vi.fn(async (..._args: unknown[]) => ({}))

vi.mock('@/api/config', () => ({ setEnvVar: (...args: unknown[]) => setEnvVar(...args) }))

vi.mock('@/contrib/runtime-loader', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  uninstallDiskPlugin: (id: string) => uninstallDiskPlugin(id)
}))

// #96969: a Desktop switch whose feature also ships an agent toolset must
// reach the same PUT /api/tools/toolsets/{name} the Toolsets tab uses.
const setToolsetEnabled = vi.fn(async (..._args: unknown[]) => ({ enabled: true, name: 'kanban', ok: true }))
const getToolsets = vi.fn(async (..._args: unknown[]): Promise<{ enabled: boolean; name: string }[]> => [])

vi.mock('@/api/toolsets', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  getToolsets: (...args: unknown[]) => getToolsets(...args),
  setToolsetEnabled: (...args: unknown[]) => setToolsetEnabled(...(args as Parameters<typeof setToolsetEnabled>))
}))

beforeEach(() => {
  $gatewayState.set('open')
  $pluginRecords.set({})
  $agentPlugins.set([])
  $agentPluginsStatus.set('ready')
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
  settleConfirm(false)
  $connection.set(null)
  queryClient.clear()
  vi.unstubAllGlobals()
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
    expect(screen.getAllByText('Agent in workbot').length).toBeGreaterThan(0)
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

  it('turns a unified package on with ONE switch: Agent on also turns its desktop half on', async () => {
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
      expect(screen.getByRole('switch', { name: 'Desktop: Meter' }).getAttribute('aria-checked')).toBe('true')
    )
    expect($pluginDecisions.get()['meter-ui']).toBe(true)
    requestGateway.mockImplementation(async () => ({ plugins: [] }))
    $pluginDecisions.set({})
  })

  it('shows a package switch Off while its desktop half is off, and one click turns both halves on', async () => {
    publishPlugin(
      { id: 'meter-ui', name: 'Meter', kind: 'disk', status: 'disabled', packageName: 'meter' },
      { activate: () => patchPlugin('meter-ui', { status: 'loaded' }), deactivate: () => undefined }
    )
    $agentPlugins.set([{ description: '', key: 'meter', name: 'meter', source: 'git', status: 'enabled', version: '1' }])
    requestGateway.mockImplementation((async (_method: string, params?: { action?: string }) =>
      params?.action === 'toggle'
        ? { ok: true, plugin: { key: 'meter', name: 'meter', status: 'enabled' } }
        : { plugins: [] }) as never)

    renderPlugins({ profile: null })

    const card = screen.getByRole('switch', { name: 'Meter' })
    expect(card.getAttribute('aria-checked')).toBe('false')

    card.click()

    await waitFor(() => expect(card.getAttribute('aria-checked')).toBe('true'))
    expect(requestGateway).toHaveBeenCalledWith(
      'plugins.manage',
      expect.objectContaining({ action: 'toggle', key: 'meter', enable: true })
    )
    expect($pluginDecisions.get()['meter-ui']).toBe(true)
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

  // #96969: the Desktop Kanban switch enabled only this app's UI panel; the
  // agent-side kanban toolset stayed off, so the board existed but the agent
  // had no kanban tools. The switch must flip both, scoped to the profile the
  // page shows (the toolset is per-profile config), and refresh the Toolsets
  // tab's cache so its row repaints.
  it('enables the kanban agent toolset when the Desktop panel is switched on', async () => {
    const invalidate = vi.spyOn(queryClient, 'invalidateQueries')
    // Panel currently off: clicking the switch turns it on.
    $pluginRecords.set({
      kanban: { id: 'kanban', name: 'Kanban', kind: 'bundled', status: 'disabled' }
    })

    renderPlugins({ profile: 'workbot', scopeLabel: 'workbot' })

    screen.getByRole('switch', { name: 'Desktop: Kanban' }).click()

    await waitFor(() => {
      expect(setToolsetEnabled).toHaveBeenCalledWith('kanban', true, 'workbot')
    })
    expect(invalidate).toHaveBeenCalledWith(expect.objectContaining({ queryKey: ['toolsets-list'] }))
    invalidate.mockRestore()
  })

  it('disables the kanban agent toolset when the Desktop panel is switched off', async () => {
    // Panel currently on: clicking the switch turns it off.
    $pluginRecords.set({
      kanban: { id: 'kanban', name: 'Kanban', kind: 'bundled', status: 'loaded' }
    })

    renderPlugins({ profile: 'workbot', scopeLabel: 'workbot' })

    screen.getByRole('switch', { name: 'Desktop: Kanban' }).click()

    await waitFor(() => {
      expect(setToolsetEnabled).toHaveBeenCalledWith('kanban', false, 'workbot')
    })
  })

  describe('Desktop Kanban switch when the toolset write fails', () => {
    // A real loader handle, so the switch's `checked` (desktop.status) and the
    // persisted decision genuinely move when the panel is toggled.
    const publishKanban = (status: 'disabled' | 'loaded') =>
      publishPlugin(
        { id: 'kanban', name: 'Kanban', kind: 'bundled', status },
        { activate: () => patchPlugin('kanban', { status: 'loaded' }), deactivate: () => undefined }
      )

    const kanbanSwitch = () => screen.getByRole<HTMLButtonElement>('switch', { name: 'Desktop: Kanban' })
    const checked = () => kanbanSwitch().getAttribute('aria-checked')
    const notices = (kind: string) => $notifications.get().filter(n => n.kind === kind)
    const toolsetReads = (enabled: boolean) => [{ enabled, name: 'kanban' }]

    // Resolves once the write attempt (and any re-read) has settled.
    const settled = () => waitFor(() => expect(kanbanSwitch().disabled).toBe(false))

    beforeEach(() => {
      $pluginDecisions.set({})
      $notifications.set([])
      window.localStorage.clear()
    })

    afterEach(() => dropPlugin('kanban'))

    it('keeps panel and tools off when enabling is rejected, then retries', async () => {
      publishKanban('disabled')
      setToolsetEnabled.mockRejectedValueOnce(new Error('HTTP 500'))
      getToolsets.mockResolvedValueOnce(toolsetReads(false))

      renderPlugins({ profile: 'workbot', scopeLabel: 'workbot' })
      fireEvent.click(kanbanSwitch())
      await waitFor(() => expect(notices('error')).toHaveLength(1))
      await settled()

      expect(checked()).toBe('false')
      expect($pluginRecords.get().kanban.status).toBe('disabled')
      expect($pluginDecisions.get()).not.toHaveProperty('kanban')
      expect(window.localStorage.getItem('hermes.desktop.pluginDecisions.v2')).toBeNull()
      expect(notices('success')).toHaveLength(0)

      // Same intended value again, backend healthy: both halves turn on.
      fireEvent.click(kanbanSwitch())
      await waitFor(() => expect(checked()).toBe('true'))

      expect(setToolsetEnabled).toHaveBeenLastCalledWith('kanban', true, 'workbot')
      expect($pluginDecisions.get().kanban).toBe(true)
      expect(notices('success')).toHaveLength(1)
    })

    it('keeps panel and tools on when disabling is rejected, then retries', async () => {
      publishKanban('loaded')
      setToolsetEnabled.mockRejectedValueOnce(new Error('HTTP 500'))
      getToolsets.mockResolvedValueOnce(toolsetReads(true))

      renderPlugins({ profile: 'workbot', scopeLabel: 'workbot' })
      fireEvent.click(kanbanSwitch())
      await waitFor(() => expect(notices('error')).toHaveLength(1))
      await settled()

      expect(checked()).toBe('true')
      expect($pluginRecords.get().kanban.status).toBe('loaded')
      expect($pluginDecisions.get()).not.toHaveProperty('kanban')
      expect(notices('success')).toHaveLength(0)

      fireEvent.click(kanbanSwitch())
      await waitFor(() => expect(checked()).toBe('false'))

      expect(setToolsetEnabled).toHaveBeenLastCalledWith('kanban', false, 'workbot')
      expect($pluginDecisions.get().kanban).toBe(false)
      expect(notices('success')).toHaveLength(1)
    })

    it('follows the backend when a timed-out write actually committed', async () => {
      publishKanban('disabled')
      setToolsetEnabled.mockRejectedValueOnce(new Error('Request timed out'))
      getToolsets.mockResolvedValueOnce(toolsetReads(true))

      renderPlugins({ profile: 'workbot', scopeLabel: 'workbot' })
      fireEvent.click(kanbanSwitch())
      await waitFor(() => expect(checked()).toBe('true'))

      expect(getToolsets).toHaveBeenCalledWith('workbot')
      expect($pluginDecisions.get().kanban).toBe(true)
      expect(notices('error')).toHaveLength(0)
    })

    it('leaves the panel alone and stays retryable when the outcome is unknown', async () => {
      publishKanban('loaded')
      setToolsetEnabled.mockRejectedValueOnce(new Error('Request timed out'))
      getToolsets.mockRejectedValueOnce(new Error('Request timed out'))

      renderPlugins({ profile: 'workbot', scopeLabel: 'workbot' })
      fireEvent.click(kanbanSwitch())
      await waitFor(() => expect(notices('error')).toHaveLength(1))
      await settled()

      expect(checked()).toBe('true')
      expect($pluginRecords.get().kanban.status).toBe('loaded')
      expect($pluginDecisions.get()).not.toHaveProperty('kanban')
      expect(notices('success')).toHaveLength(0)
    })
  })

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

  it('shows byte conflicts without SHAs and offers the local claim', async () => {
    $connection.set({ ...connectionFixture, mode: 'local' })
    const owner = { kind: 'remote', backend: 'homelab' }
    $agentPlugins.set([{ description: '', key: 'demo-weather', name: 'demo-weather', source: 'user', status: 'enabled', version: '1' }])
    $pluginRecords.set({ weather: { id: 'weather', name: 'Weather', kind: 'disk', status: 'disabled', packageName: 'demo-weather', packageOwner: owner, packageConflict: { name: 'demo-weather', owner, localSource: '/local/desktop', linked: false } } } as never)
    vi.stubGlobal('hermesDesktop', { claimDesktopHalf: vi.fn() })
    renderPlugins({ profile: null })
    expect((await screen.findByRole('alert')).textContent).toMatch(/differs/i)
    expect(screen.getByRole('button', { name: "Use this computer's copy" })).toBeTruthy()
  })

  it('reports a local claim that leaves remote ownership unchanged', async () => {
    $notifications.set([])
    $connection.set({ ...connectionFixture, mode: 'local' })
    const owner = { kind: 'remote', backend: 'homelab' }
    $agentPlugins.set([{ description: '', key: 'demo-weather', name: 'demo-weather', source: 'user', status: 'enabled', version: '1' }])
    $pluginRecords.set({ weather: { id: 'weather', name: 'Weather', kind: 'disk', status: 'disabled', packageName: 'demo-weather', packageOwner: owner, packageConflict: { name: 'demo-weather', owner, localSource: '/local/desktop', linked: false } } } as never)
    vi.stubGlobal('hermesDesktop', { claimDesktopHalf: vi.fn().mockResolvedValue({ published: [], refused: [], conflicts: [], unknownOwners: [] }) })
    renderPlugins({ profile: null })
    fireEvent.click(await screen.findByRole('button', { name: "Use this computer's copy" }))
    await waitFor(() => expect($notifications.get().some(n => n.kind === 'error')).toBe(true))
  })

  it('offers explicit linked replacement without a local SHA', async () => {
    $connection.set({ ...connectionFixture, mode: 'remote', connectionId: 'homelab' })
    $agentPlugins.set([{ description: '', key: 'demo-weather', name: 'demo-weather', source: 'git', status: 'enabled', has_desktop_half: true, installed_repo: 'https://example.test/repo', installed_sha: 'b'.repeat(40), version: '1' }])
    $pluginRecords.set({ weather: { id: 'weather', name: 'Weather', kind: 'disk', status: 'disabled', packageName: 'demo-weather', packageOwner: { kind: 'local', home: '/home/test' }, packageLinked: true } } as never)
    const install = vi.fn().mockResolvedValue({ ok: false, ownerConflict: true })
    vi.stubGlobal('hermesDesktop', { installDesktopPlugin: install })
    renderPlugins({ profile: null })
    fireEvent.click(await screen.findByRole('button', { name: /Replace my linked copy/ }))
    await waitFor(() => expect(install).toHaveBeenCalledWith(expect.objectContaining({ overrideLinked: true })))
  })

  it.each([false, true])('keeps enabled=%s through both ownership actions', async enabled => {
    $pluginDecisions.set({ weather: enabled })
    $connection.set({ ...connectionFixture, mode: 'remote', connectionId: 'homelab' })
    const sha = 'b'.repeat(40)
    $agentPlugins.set([{ description: '', key: 'demo-weather', name: 'demo-weather', source: 'git', status: 'enabled', has_desktop_half: true, installed_repo: 'https://example.test/repo', installed_sha: sha, version: '1' }])
    $pluginRecords.set({ weather: { id: 'weather', name: 'Weather', kind: 'disk', status: enabled ? 'loaded' : 'disabled', packageName: 'demo-weather', packageOwner: { kind: 'local', home: '/home/test' }, packageLinked: true } } as never)

    const install = vi.fn(async () => {
      patchPlugin('weather', { packageOwner: { kind: 'remote', backend: 'homelab', sha }, packageOrigin: { sha }, packageLinked: false, packageConflict: { name: 'demo-weather', owner: { kind: 'remote', backend: 'homelab', sha }, localSource: '/local/desktop', linked: true } })

      return { ok: true, pluginName: 'demo-weather' }
    })

    const claim = vi.fn(async () => {
      patchPlugin('weather', { packageOwner: { kind: 'local', home: '/home/test' }, packageConflict: undefined })

      return { published: [], refused: [], conflicts: [], unknownOwners: [] }
    })

    vi.stubGlobal('hermesDesktop', { installDesktopPlugin: install, claimDesktopHalf: claim })
    renderPlugins({ profile: null })
    fireEvent.click(await screen.findByRole('button', { name: /Replace my linked copy/ }))
    await waitFor(() => expect($pluginRecords.get().weather.packageOwner?.kind).toBe('remote'))
    await waitFor(() => expect(screen.getByRole('button', { name: "Use this computer's copy" }).hasAttribute('disabled')).toBe(false))
    expect($pluginDecisions.get().weather).toBe(enabled)
    fireEvent.click(screen.getByRole('button', { name: "Use this computer's copy" }))
    await waitFor(() => expect($pluginRecords.get().weather.packageOwner?.kind).toBe('local'))
    expect($pluginDecisions.get().weather).toBe(enabled)
    $pluginDecisions.set({})
  })

  it('offers remote reinstall at the installed SHA for a mismatch', async () => {
    $connection.set({ ...connectionFixture, mode: 'remote', connectionId: 'homelab' })
    const sha = 'b'.repeat(40)
    $agentPlugins.set([{ description: '', key: 'demo-weather', name: 'demo-weather', source: 'git', status: 'enabled', has_desktop_half: true, installed_repo: 'https://example.test/repo', installed_sha: sha, version: '1' }])
    $pluginRecords.set({ weather: { id: 'weather', name: 'Weather', kind: 'disk', status: 'disabled', packageName: 'demo-weather', packageOrigin: { sha: 'a'.repeat(40) }, packageOwner: { kind: 'local', home: '/home/test' } } } as never)
    const install = vi.fn().mockResolvedValue({ ok: false, ownerConflict: true })
    vi.stubGlobal('hermesDesktop', { installDesktopPlugin: install })
    renderPlugins({ profile: null })
    fireEvent.click(await screen.findByRole('button', { name: /Reinstall from homelab/ }))
    await waitFor(() => expect(install).toHaveBeenCalledWith(expect.objectContaining({ force: true, sha, backend: 'homelab' })))
  })

  it('offers orphan removal only on its owning remote backend', async () => {
    $connection.set({ ...connectionFixture, mode: 'remote', connectionId: 'homelab' })
    $agentPlugins.set([])
    $pluginRecords.set({ weather: { id: 'weather', name: 'Weather', kind: 'disk', status: 'disabled', packageName: 'demo-weather', packageOwner: { kind: 'remote', backend: 'homelab' } } } as never)
    const release = vi.fn().mockResolvedValue({ published: [], refused: [], conflicts: [] })
    vi.stubGlobal('hermesDesktop', { releaseDesktopHalf: release })
    renderPlugins({ profile: null })
    fireEvent.click(await screen.findByRole('button', { name: /Remove orphaned desktop half/ }))
    await waitFor(() => expect(release).toHaveBeenCalledWith({ name: 'demo-weather', owner: { kind: 'remote', backend: 'homelab' } }))
  })

  it('lets the user claim the local copy from a mismatch', async () => {
    $connection.set({ ...connectionFixture, mode: 'remote', connectionId: 'homelab' })
    $agentPlugins.set([{ description: '', key: 'demo-weather', name: 'demo-weather', source: 'git', status: 'enabled', has_desktop_half: true, installed_sha: 'b'.repeat(40), version: '1' }])
    $pluginRecords.set({ weather: { id: 'weather', name: 'Weather', kind: 'disk', status: 'disabled', packageName: 'demo-weather', packageOrigin: { sha: 'a'.repeat(40) }, packageOwner: { kind: 'remote', backend: 'other', sha: 'a'.repeat(40) } } } as never)
    const claim = vi.fn().mockResolvedValue({ published: [], refused: [], conflicts: [], unknownOwners: [] })
    vi.stubGlobal('hermesDesktop', { claimDesktopHalf: claim })
    renderPlugins({ profile: null })
    fireEvent.click(await screen.findByRole('button', { name: "Use this computer's copy" }))
    await waitFor(() => expect(claim).toHaveBeenCalledWith({ name: 'demo-weather', owner: 'local' }))
  })

  it('shows a persistent warning when the owning desktop SHA differs from the current backend', async () => {
    $connection.set({ ...connectionFixture, mode: 'remote', connectionId: 'homelab' })
    $agentPlugins.set([{ description: '', key: 'demo-weather', name: 'demo-weather', source: 'git', status: 'enabled', has_desktop_half: true, installed_sha: 'b'.repeat(40), version: '1' }])
    $pluginRecords.set({ weather: { id: 'weather', name: 'Weather', kind: 'disk', status: 'loaded', packageName: 'demo-weather', packageOrigin: { sha: 'a'.repeat(40) }, packageOwner: { kind: 'remote', backend: 'other', sha: 'a'.repeat(40) } } } as never)
    renderPlugins({ profile: null })
    expect(await screen.findByText(/Desktop half.*other.*aaaaaaaa.*bbbbbbbb/i)).toBeTruthy()
  })

  it('releases the active remote backend after successful agent removal', async () => {
    $connection.set({ ...connectionFixture, mode: 'remote', connectionId: 'homelab' })
    $agentPlugins.set([{ description: '', key: 'demo-weather', name: 'demo-weather', source: 'git', status: 'enabled', version: '1' }])
    const release = vi.fn().mockResolvedValue({ published: [], refused: [], conflicts: [], unknownOwners: [] })
    vi.stubGlobal('hermesDesktop', { releaseDesktopHalf: release })
    requestGateway.mockImplementation(async (_method, params) => params?.action === 'remove' ? { ok: true } : { plugins: $agentPlugins.get() })
    renderPlugins({ profile: null })
    screen.getByRole('button', { name: 'Uninstall: demo-weather' }).click()
    await waitFor(() => expect($confirmRequest.get()).not.toBeNull())
    settleConfirm(true)
    await waitFor(() => expect(release).toHaveBeenCalledWith({ name: 'demo-weather', owner: { kind: 'remote', backend: 'homelab' } }))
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
})
