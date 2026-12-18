import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { MemoryRouter, useLocation } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $pluginDecisions, $pluginRecords, dropPlugin, publishPlugin } from '@/contrib/plugins-store'
import {
  $agentPlugins,
  $agentPluginsOwnerKey,
  $agentPluginsProfile,
  $agentPluginsStatus,
  type AgentPluginRow,
  type GatewayRequest,
  loadAgentPlugins
} from '@/store/agent-plugins'
import { $confirmRequest, settleConfirm } from '@/store/confirm'

import { bulkDelta, type CollectionItem, MemoryCollection, PluginsCollection, SwitchCollection } from './collection-page'
import { AgentSettingsEditor } from './settings-editor'

const { request } = vi.hoisted(() => ({
  request: vi.fn(async (_method: string, _params?: Record<string, unknown>): Promise<unknown> => ({ plugins: [] }))
}))

const saveFields = vi.fn(async (_writes: { key: string; value: unknown }[]) => ({}))

vi.mock('./use-config-field-save', () => ({
  useConfigFieldSave: () => ({
    config: { data: {} },
    get: () => true,
    saveFields
  })
}))

const owner = { connectionId: 'homelab', profile: 'workbot' }

/** The params of the first `plugins.manage` call with this action, if any. */
const manageCall = (action: string) =>
  request.mock.calls.find(([method, params]) => method === 'plugins.manage' && params?.action === action)?.[1]
const setToolsetEnabled = vi.fn(async (..._args: unknown[]) => ({ enabled: true, name: 'kanban', ok: true }))
const uninstallDiskPlugin = vi.fn(async (_id: string) => ({ ok: true }))

vi.mock('../settings/settings-owner-request', () => ({
  useSettingsGatewayRequest: () => Object.assign(request, { ownerKey: '["homelab","workbot"]' })
}))
vi.mock('@/api/toolsets', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  getToolsets: vi.fn(async () => []),
  setToolsetEnabled: (...args: unknown[]) => setToolsetEnabled(...args)
}))
const discoverRuntimePlugins = vi.fn(async () => undefined)

vi.mock('@/contrib/runtime-loader', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  discoverRuntimePlugins: () => discoverRuntimePlugins(),
  uninstallDiskPlugin: (id: string) => uninstallDiskPlugin(id)
}))

beforeEach(() => {
  $agentPlugins.set([])
  $agentPluginsProfile.set('workbot')
  $agentPluginsOwnerKey.set('["homelab","workbot"]')
  $agentPluginsStatus.set('ready')
  $pluginRecords.set({})
  $pluginDecisions.set({})
  request.mockReset()
  request.mockImplementation(async () => ({ plugins: [] }))
  setToolsetEnabled.mockClear()
  uninstallDiskPlugin.mockClear()
  discoverRuntimePlugins.mockClear()
})

afterEach(() => {
  cleanup()
  saveFields.mockReset()
  saveFields.mockResolvedValue({})
  dropPlugin('kanban')
  dropPlugin('accent-picker')
  $pluginRecords.set({})
  $pluginDecisions.set({})
  settleConfirm(false)
})

const items: CollectionItem[] = [
  { enabled: true, id: 'a', name: 'A' },
  { enabled: false, id: 'b', name: 'B' },
  { enabled: false, id: 'c', name: 'Needs setup', needsSetup: 'Needs a key' }
]

describe('collection page states', () => {
  it('shows a real loading state, never the load-failure copy', () => {
    render(
      <SwitchCollection
        bulkNoun="Items"
        failed={false}
        items={[]}
        loading
        onRetry={() => {}}
        onToggle={async () => {}}
        onToggleAll={async () => {}}
        searchPlaceholder="Search items"
      />
    )

    expect(screen.getByText('On')).toBeTruthy()
    expect(window.document.querySelector('[aria-busy="true"]')).toBeTruthy()
    expect(screen.queryByText('Couldn’t load this list.')).toBeNull()
  })

  it('shows the load failure with a working Retry', () => {
    const retry = vi.fn()
    render(
      <SwitchCollection
        bulkNoun="Items"
        failed
        items={[]}
        loading={false}
        onRetry={retry}
        onToggle={async () => {}}
        onToggleAll={async () => {}}
        searchPlaceholder="Search items"
      />
    )

    expect(screen.getByRole('alert').textContent).toContain('Couldn’t load this list.')
    fireEvent.click(screen.getByRole('button', { name: 'Retry' }))
    expect(retry).toHaveBeenCalledOnce()
  })

  it('computes only the eligible delta for a bulk flip', () => {
    expect(bulkDelta(items, false).map(item => item.id)).toEqual(['a'])
    expect(bulkDelta(items, true).map(item => item.id)).toEqual(['b'])
  })

  it('offers Turn all off when every eligible row is on, ignoring setup rows', () => {
    const onToggleAll = vi.fn(async () => {})
    render(
      <SwitchCollection
        bulkNoun="Items"
        failed={false}
        items={[
          { enabled: true, id: 'a', name: 'A' },
          { enabled: false, id: 'c', name: 'Needs setup', needsSetup: 'Needs a key' }
        ]}
        loading={false}
        onRetry={() => {}}
        onToggle={async () => {}}
        onToggleAll={onToggleAll}
        searchPlaceholder="Search items"
      />
    )

    fireEvent.click(screen.getByRole('button', { name: 'Turn all off' }))
    expect(onToggleAll).toHaveBeenCalledWith(false)
  })

  it('gives a needs-setup row its reason under the name and Set up in place of the switch, no badge', () => {
    const onSetup = vi.fn()
    const view = render(
      <SwitchCollection
        bulkNoun="Items"
        failed={false}
        items={[
          { enabled: true, id: 'a', name: 'A' },
          {
            description: 'Read and send mail',
            enabled: true,
            id: 'google',
            name: 'google-workspace',
            needsSetup: 'Needs a Google sign-in'
          }
        ]}
        loading={false}
        onRetry={() => {}}
        onSetup={onSetup}
        onToggle={async () => {}}
        onToggleAll={async () => {}}
        searchPlaceholder="Search items"
      />
    )

    const row = screen.getByText('google-workspace').closest('.agent-collection-row') as HTMLElement
    const reason = row.querySelector('.agent-collection-row-reason')

    expect(reason?.textContent).toBe('Needs a Google sign-in')
    expect(reason?.previousElementSibling?.textContent).toBe('google-workspace')
    expect(row.querySelector('[data-slot="status-label"], .status-label')).toBeNull()
    expect(row.querySelector('[role="switch"]')).toBeNull()
    expect(row.querySelector('a')).toBeNull()

    const setUp = screen.getByRole('button', { name: 'Set up' })

    expect(setUp.getAttribute('aria-describedby')).toBe(reason?.id)
    fireEvent.click(setUp)
    expect(onSetup).toHaveBeenCalledWith(expect.objectContaining({ id: 'google' }))
    // The row that is set up keeps its switch.
    expect(view.container.querySelectorAll('[role="switch"]')).toHaveLength(1)
  })

  it('retries the failed memory write from the banner', async () => {
    saveFields.mockRejectedValueOnce(new Error('gateway down'))
    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })

    render(
      <QueryClientProvider client={client}>
        <MemoryRouter>
          <MemoryCollection owner={{ connectionId: 'local', profile: 'default' }} />
        </MemoryRouter>
      </QueryClientProvider>
    )

    fireEvent.click(screen.getByRole('switch', { name: 'Memory: On' }))
    fireEvent.click(await screen.findByRole('button', { name: 'Retry' }))

    await waitFor(() => expect(saveFields).toHaveBeenCalledTimes(2))
    expect(saveFields.mock.calls[1]?.[0]).toEqual([{ key: 'memory.memory_enabled', value: false }])
  })
})

describe('PluginsCollection', () => {
  const renderPlugins = () =>
    render(
      <MemoryRouter>
        <PluginsCollection owner={owner} />
      </MemoryRouter>
    )

  /** Open a plugin row's trailing ⋯ menu and return its destructive Uninstall item. */
  const openRowMenu = async (name: string) => {
    const trigger = screen.getAllByRole('button', { name: `Show more: ${name}` }).at(-1)!
    fireEvent.pointerDown(trigger, { button: 0, pointerType: 'mouse' })
    fireEvent.pointerUp(trigger, { button: 0, pointerType: 'mouse' })
    fireEvent.click(trigger)

    return screen.findByRole('menuitem', { name: 'Uninstall' })
  }

  it('says when the agent has another version of a package than the app runs, and switches only on request', async () => {
    const adoptDesktopHalf = vi.fn(async () => ({ published: ['/home/u/desktop-plugins/xpanel'], refused: [] }))
    vi.stubGlobal('hermesDesktop', { ...window.hermesDesktop, adoptDesktopHalf })
    $agentPlugins.set([
      {
        description: '',
        has_desktop_half: true,
        install_dir: '/home/u/profiles/workbot/plugins/xpanel',
        key: 'xpanel',
        name: 'xpanel',
        source: 'git',
        status: 'enabled',
        version: '2.0.0'
      }
    ])
    $pluginRecords.set({
      xpanel: {
        file: '/home/u/desktop-plugins/xpanel/plugin.js',
        id: 'xpanel',
        kind: 'disk',
        name: 'XPanel',
        packageName: 'xpanel',
        packageVersion: '1.0.0',
        status: 'loaded'
      }
    })

    try {
      renderPlugins()

      expect(screen.getByText('workbot has v2.0.0 · the app is running v1.0.0')).toBeTruthy()
      expect(adoptDesktopHalf).not.toHaveBeenCalled()

      fireEvent.click(screen.getByRole('button', { name: 'Use v2.0.0 in the app' }))

      await waitFor(() => expect(adoptDesktopHalf).toHaveBeenCalledWith({ name: 'xpanel', profile: 'workbot' }))
      await waitFor(() => expect(discoverRuntimePlugins).toHaveBeenCalled())

      // The same version on both sides is not a mismatch.
      cleanup()
      $pluginRecords.set({ xpanel: { ...$pluginRecords.get().xpanel, packageVersion: '2.0.0' } })
      renderPlugins()
      expect(screen.queryByText(/the app is running/)).toBeNull()
    } finally {
      vi.unstubAllGlobals()
    }
  })

  it.each(['confirm', 'switched agent', 'retry'])(
    'marks only this agent’s idle plugin once and turns off only its agent half, for this owner (%s)',
    async outcome => {
      const idle = { components: [], last_used: 1, observed_since: 0, state: 'idle' as const, window_days: 30 }
      $agentPlugins.set([
        {
          activity: idle,
          description: '',
          has_desktop_half: true,
          key: 'xpanel',
          name: 'xpanel',
          source: 'user',
          status: 'enabled',
          tools: ['xpanel_lookup'],
          version: '1'
        },
        {
          activity: { ...idle, state: 'active' },
          description: '',
          key: 'busy',
          name: 'busy',
          source: 'user',
          status: 'enabled',
          tools: ['busy_lookup'],
          version: '1'
        }
      ])
      publishPlugin(
        { id: 'xpanel-ui', kind: 'disk', name: 'XPanel', packageName: 'xpanel', status: 'loaded' },
        { activate: () => undefined, deactivate: () => undefined }
      )
      request.mockImplementation(async (_method, params) =>
        params?.action === 'toggle'
          ? { ok: true, plugin: { key: 'xpanel', name: 'xpanel', status: 'not enabled' } }
          : { plugins: $agentPlugins.get() }
      )

      renderPlugins()

      // One marker, on the agent row only: not on the active plugin, not on its app-wide desktop half.
      const markers = screen.getAllByTestId('plugin-unused-marker')
      expect(markers).toHaveLength(1)
      expect(markers[0].closest('.agent-collection-row')?.textContent).toContain('xpanel')
      fireEvent.click(markers[0])
      // This page switches the agent half only, so the review never warns about every agent.
      expect((await screen.findByTestId('plugin-disable-review')).textContent).toContain('xpanel_lookup')
      expect(screen.queryByTestId('plugin-disable-desktop-wide')).toBeNull()

      if (outcome === 'switched agent') {
        act(() => $agentPluginsOwnerKey.set('["homelab","otherbot"]'))
        await waitFor(() => expect(screen.queryByRole('button', { name: 'Turn off' })).toBeNull())
        expect(manageCall('toggle')).toBeUndefined()

        return
      }

      if (outcome === 'retry') {
        request.mockResolvedValueOnce({ ok: false })
        fireEvent.click(screen.getByRole('button', { name: 'Turn off' }))
        await waitFor(() => expect(screen.getByRole('dialog').textContent).toContain('Couldn’t save'))
        expect($agentPlugins.get()[0].status).toBe('enabled')
      }

      fireEvent.click(screen.getByRole('button', { name: 'Turn off' }))
      await waitFor(() =>
        expect(manageCall('toggle')).toEqual(
          expect.objectContaining({ enable: false, key: 'xpanel', profile: 'workbot' })
        )
      )
      expect($pluginDecisions.get()['xpanel-ui']).toBeUndefined()
      expect($pluginRecords.get()['xpanel-ui']?.status).toBe('loaded')
    }
  )

  it('lists bundled and user-installed desktop plugins under Runs in the app', async () => {
    $agentPlugins.set([
      { description: '', key: 'langfuse', name: 'Langfuse', source: 'user', status: 'enabled', version: '1' }
    ])
    $pluginRecords.set({
      'accent-picker': {
        file: '/home/u/desktop-plugins/accent-picker/plugin.js',
        id: 'accent-picker',
        kind: 'disk',
        name: 'Accent Picker',
        status: 'loaded'
      },
      'hermes-bots': { id: 'hermes-bots', kind: 'bundled', name: 'Bot Mode', status: 'disabled' },
      kanban: { id: 'kanban', kind: 'bundled', name: 'Kanban', status: 'loaded' }
    })

    renderPlugins()

    expect(screen.getByText('Runs in the app')).toBeTruthy()
    expect(screen.getByRole('switch', { name: 'Kanban: On' })).toBeTruthy()
    expect(screen.getByRole('switch', { name: 'Bot Mode: Off' })).toBeTruthy()
    expect(screen.getByRole('switch', { name: 'Accent Picker: On' })).toBeTruthy()
    // Removal is behind the row's ⋯ menu, never a naked button beside the switch.
    expect(screen.queryByRole('button', { name: 'Uninstall: Accent Picker' })).toBeNull()
    expect(screen.getByRole('button', { name: 'Show more: Accent Picker' })).toBeTruthy()
    expect(screen.queryByRole('button', { name: 'Show more: Kanban' })).toBeNull()
    expect(screen.getByRole('switch', { name: 'Langfuse: On' })).toBeTruthy()
    expect(await openRowMenu('Accent Picker')).toBeTruthy()
  })

  it('toggles kanban for the app and its toolset on this agent’s backend', async () => {
    publishPlugin(
      { id: 'kanban', kind: 'bundled', name: 'Kanban', status: 'disabled' },
      { activate: () => undefined, deactivate: () => undefined }
    )

    renderPlugins()
    fireEvent.click(screen.getByRole('switch', { name: 'Kanban: Off' }))

    await waitFor(() => expect($pluginDecisions.get().kanban).toBe(true))
    expect(setToolsetEnabled).toHaveBeenCalledWith('kanban', true, owner)
  })

  it('uninstalls a user-installed desktop plugin after confirmation', async () => {
    $pluginRecords.set({
      'accent-picker': {
        file: '/home/u/desktop-plugins/accent-picker/plugin.js',
        id: 'accent-picker',
        kind: 'disk',
        name: 'Accent Picker',
        status: 'loaded'
      }
    })

    renderPlugins()

    fireEvent.click(await openRowMenu('Accent Picker'))

    await waitFor(() => expect($confirmRequest.get()?.title).toContain('Accent Picker'))
    expect(uninstallDiskPlugin).not.toHaveBeenCalled()

    settleConfirm(true)

    await waitFor(() => expect(uninstallDiskPlugin).toHaveBeenCalledWith('accent-picker'))
  })

  it('uninstalls and updates a user-installed agent plugin, never a bundled one', async () => {
    $agentPlugins.set([
      {
        catalog_name: 'langfuse',
        catalog_version: '2.0.0',
        description: '',
        key: 'langfuse',
        name: 'Langfuse',
        source: 'user',
        status: 'enabled',
        update_available: true,
        version: '1'
      },
      { description: '', key: 'memory', name: 'Memory', source: 'bundled', status: 'enabled', version: '1' }
    ])
    request.mockImplementation(async (_method, params) =>
      params?.action === 'list' ? { plugins: $agentPlugins.get() } : { ok: true }
    )

    renderPlugins()
    expect(screen.queryByRole('button', { name: 'Show more: Memory' })).toBeNull()

    fireEvent.click(screen.getByRole('button', { name: 'Update to 2.0.0' }))
    await waitFor(() => expect(manageCall('update')).toMatchObject({ name: 'langfuse', profile: 'workbot' }))

    fireEvent.click(await openRowMenu('Langfuse'))
    await waitFor(() => expect($confirmRequest.get()?.title).toContain('Langfuse'))
    expect(manageCall('remove')).toBeUndefined()

    settleConfirm(true)

    await waitFor(() => expect(manageCall('remove')).toMatchObject({ name: 'langfuse', profile: 'workbot' }))
  })

  /** Load `plugins` as `workbot`'s list through the real store, so the page's request owns it. */
  async function loadWorkbot(plugins: AgentPluginRow[]) {
    $agentPlugins.set(plugins)
    request.mockImplementation(async (_method, params) =>
      params?.action === 'list' ? { plugins: $agentPlugins.get() } : { ok: true }
    )
    await loadAgentPlugins(Object.assign(request, { ownerKey: '["homelab","workbot"]' }) as GatewayRequest, 'workbot')
    request.mockClear()
  }

  const user = (key: string, name: string): AgentPluginRow => ({
    description: '',
    key,
    name,
    source: 'user',
    status: 'enabled',
    version: '1'
  })

  async function uninstall(name: string) {
    fireEvent.click(await openRowMenu(name))
    await waitFor(() => expect($confirmRequest.get()?.title).toContain(name))
    settleConfirm(true)
  }

  it('offers Update for a catalog install pinned at its SHA, plus Uninstall for agent and desktop plugins', async () => {
    // A catalog install records `pinned: true` at the reviewed SHA, so `pinned_sha` is set on every
    // catalog install. `update_available` alone decides whether the row has a newer catalog pin.
    $agentPlugins.set([
      {
        catalog_name: 'langfuse',
        catalog_sha: 'b'.repeat(40),
        catalog_tier: 'community',
        catalog_version: '2.0.0',
        description: '',
        installed_sha: 'a'.repeat(40),
        key: 'langfuse',
        name: 'Langfuse',
        pinned_sha: 'a'.repeat(40),
        source: 'git',
        status: 'enabled',
        update_available: true,
        version: '1.0.0'
      }
    ])
    $pluginRecords.set({
      toolbox: { id: 'toolbox', kind: 'disk', name: 'Toolbox', status: 'loaded' }
    })
    request.mockImplementation(async (_method, params) =>
      params?.action === 'list' ? { plugins: $agentPlugins.get() } : { ok: true }
    )

    render(
      <MemoryRouter>
        <PluginsCollection owner={owner} />
      </MemoryRouter>
    )

    expect(screen.getByRole('button', { name: 'Show more: Langfuse' })).toBeTruthy()
    expect(screen.getByRole('button', { name: 'Show more: Toolbox' })).toBeTruthy()
    expect(screen.queryByRole('button', { name: 'Uninstall: Langfuse' })).toBeNull()

    fireEvent.click(screen.getByRole('button', { name: 'Update to 2.0.0' }))
    await waitFor(() => expect(manageCall('update')).toMatchObject({ name: 'langfuse', profile: 'workbot' }))
  })

  it('uninstalls the plugin the user picked when two installs share a name, and keeps the other', async () => {
    await loadWorkbot([user('first/demo-review', 'demo-review'), user('second/demo-review', 'demo-review')])
    renderPlugins()

    await uninstall('demo-review')

    await waitFor(() => expect(manageCall('remove')).toMatchObject({ name: 'second/demo-review' }))
    await waitFor(() => expect($agentPlugins.get().map(row => row.key)).toEqual(['first/demo-review']))
  })

  // The app's desktop halves are copied from this machine's plugins folder: removing a plugin from an
  // agent here refreshes them; an agent on another machine only reloads its list.
  it.each([
    ['this machine', 'local', 1],
    ['another machine', 'homelab', 0]
  ])('after an uninstall from an agent on %s, refreshes the app’s desktop halves only for this machine’s agents', async (_where, connectionId, rescans) => {
    await loadWorkbot([user('langfuse', 'Langfuse')])
    render(
      <MemoryRouter>
        <PluginsCollection owner={{ connectionId, profile: 'workbot' }} />
      </MemoryRouter>
    )

    await uninstall('Langfuse')

    await waitFor(() => expect(manageCall('list')).toBeDefined())
    expect(discoverRuntimePlugins).toHaveBeenCalledTimes(rescans)
  })

  it('still refreshes the desktop halves when the user opens another agent mid-uninstall, without repainting its list', async () => {
    await loadWorkbot([user('langfuse', 'Langfuse')])
    let finishRemove: (value: unknown) => void = () => undefined
    request.mockImplementation(async (_method, params) =>
      params?.action === 'remove' ? new Promise(resolve => (finishRemove = resolve)) : { plugins: [] }
    )
    const page = render(
      <MemoryRouter>
        <PluginsCollection owner={{ connectionId: 'local', profile: 'workbot' }} />
      </MemoryRouter>
    )

    await uninstall('Langfuse')
    await waitFor(() => expect(manageCall('remove')).toBeDefined())
    page.unmount()

    const research = Object.assign(
      vi.fn(async () => ({ plugins: [user('exa', 'Exa')] })),
      { ownerKey: '["homelab","research"]' }
    ) as unknown as GatewayRequest
    await loadAgentPlugins(research, 'research')
    finishRemove({ ok: true })

    await waitFor(() => expect(discoverRuntimePlugins).toHaveBeenCalledTimes(1))
    expect(manageCall('list')).toBeUndefined()
    expect($agentPlugins.get().map(row => row.key)).toEqual(['exa'])
  })

  it('opens an agent plugin settings form via ?agent=<key> without stacking CapabilitiesView above it (HADESK-622)', async () => {
    let currentSearch = ''
    function LocationProbe() {
      currentSearch = useLocation().search

      return null
    }

    const configurable: AgentPluginRow = {
      description: 'Writes review summaries',
      key: 'review-notes',
      name: 'Review Notes',
      settings_schema: [
        {
          description: '',
          key: 'destination',
          label: 'Destination',
          required: false,
          type: 'string',
          value: '#reviews'
        }
      ],
      source: 'user',
      status: 'enabled',
      version: '1.0.0'
    }

    await loadWorkbot([configurable])

    const listView = render(
      <MemoryRouter initialEntries={['/settings?agentProfile=workbot&connection=homelab&panel=capabilities&tab=plugins']}>
        <LocationProbe />
        <PluginsCollection owner={owner} />
      </MemoryRouter>
    )

    fireEvent.click(screen.getByRole('button', { name: 'Settings: Review Notes' }))

    const params = new URLSearchParams(currentSearch)
    expect(params.get('tab')).toBe('plugins')
    expect(params.get('agent')).toBe('review-notes')
    expect(params.get('plugin')).toBeNull()
    expect(params.get('agentProfile')).toBe('workbot')
    expect(params.get('connection')).toBe('homelab')
    listView.unmount()

    // Navigating to that exact URL renders the plugin's schema form directly, with no CapabilitiesView above it.
    const queryClient = new QueryClient({ defaultOptions: { queries: { retry: false } } })
    const { container } = render(
      <QueryClientProvider client={queryClient}>
        <MemoryRouter initialEntries={[`/settings${currentSearch}`]}>
          <AgentSettingsEditor
            chrome={false}
            onClose={vi.fn()}
            onConfigSaved={vi.fn()}
            onMainModelChanged={vi.fn()}
            onProfileRenamed={vi.fn()}
            owner={owner}
          />
        </MemoryRouter>
      </QueryClientProvider>
    )

    const input = await screen.findByLabelText('Destination')
    expect((input as HTMLInputElement).value).toBe('#reviews')
    expect(container.querySelector('.agent-settings-capabilities')).toBeNull()
  })
})
