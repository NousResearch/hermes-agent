import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { MemoryRouter, useLocation } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $pluginDecisions, $pluginRecords, dropPlugin, publishPlugin } from '@/contrib/plugins-store'
import { queryClient as sharedQueryClient } from '@/lib/query-client'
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
import { $pluginUpdateReviews, reviewsFromRows, setPluginReviews } from '@/store/plugin-update-reviews'
import type { SkillInfo } from '@/types/hermes'

import { skillsQueryKey } from '../capabilities/skills/skills-data'

import {
  AgentCollectionPage,
  bulkDelta,
  type CollectionItem,
  MemoryCollection,
  PluginsCollection,
  SwitchCollection
} from './collection-page'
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
const getSkills = vi.fn(async (..._args: unknown[]): Promise<SkillInfo[]> => [])
const setSkillEnabled = vi.fn(async (..._args: unknown[]) => ({ enabled: true, name: 'twin', ok: true }))
const uninstallDiskPlugin = vi.fn(async (_id: string) => ({ ok: true }))

vi.mock('../settings/settings-owner-request', () => ({
  useSettingsGatewayRequest: () => Object.assign(request, { ownerKey: '["homelab","workbot"]' })
}))
vi.mock('@/api/skills', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  getSkills: (...args: unknown[]) => getSkills(...args),
  setSkillEnabled: (...args: unknown[]) => setSkillEnabled(...args)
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
  $pluginUpdateReviews.set({})
  request.mockReset()
  // The page reads its list on every visit: answer with whatever the test put in it.
  request.mockImplementation(async () => ({ plugins: $agentPlugins.get() }))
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

  it('puts updates that wait for the person in their own first section, with the reason', () => {
    const plugin = (name: string, more: Partial<AgentPluginRow> = {}): AgentPluginRow => ({
      description: '',
      key: name,
      name,
      source: 'git',
      status: 'enabled',
      version: '1',
      ...more
    })

    const waiting = { update_available: true, update_target: '2.0.0' }
    $agentPlugins.set([
      plugin('settled'),
      plugin('ordinary', { ...waiting, update_review_status: 'available' }),
      plugin('widened', { ...waiting, update_review_detail: 'Adds hooks: on_tool_start.', update_review_status: 'needs_review' }),
      plugin('too-new', { ...waiting, status: 'disabled', update_review_status: 'needs_hermes' })
    ])
    renderPlugins()

    const section = (title: string) => screen.getByRole('heading', { name: title }).closest('section')!
    const first = section('Updates waiting for you')

    expect(screen.getAllByRole('heading')[0].textContent).toBe('Updates waiting for you')
    expect(within(first).getAllByRole('switch')).toHaveLength(2)
    expect(within(first).getByText('This update needs your review. Adds hooks: on_tool_start.')).toBeTruthy()
    // Its Update button is the review; the one this Hermes is too old for offers none.
    expect(within(first).getAllByRole('button', { name: 'Update to 2.0.0' })).toHaveLength(1)
    expect(within(section('On')).getAllByRole('switch')).toHaveLength(2)
    expect(screen.queryByRole('heading', { name: 'Off' })).toBeNull()
  })

  it('reads its list again on a later visit, and when a review turns up while it is open', async () => {
    const notes: AgentPluginRow = { description: '', key: 'notes', name: 'notes', source: 'git', status: 'enabled', version: '1' }
    const waiting = (target: string): AgentPluginRow => ({
      ...notes,
      update_available: true,
      update_review_detail: `Adds tools in ${target}.`,
      update_review_status: 'needs_review',
      update_target: target
    })

    renderPlugins()
    request.mockImplementation(async () => ({ plugins: [notes] }))
    act(() => $agentPlugins.set([notes]))
    await screen.findByText('notes')
    cleanup()

    // The shared list is still this agent's and still 'ready', but the update was refused since.
    request.mockImplementation(async () => ({ plugins: [waiting('2.0.0')] }))
    renderPlugins()
    expect(await screen.findByText(/Adds tools in 2\.0\.0\./)).toBeTruthy()

    request.mockImplementation(async () => ({ plugins: [waiting('3.0.0')] }))
    act(() => setPluginReviews(owner, reviewsFromRows([waiting('3.0.0')])))
    expect(await screen.findByRole('button', { name: 'Update to 3.0.0' })).toBeTruthy()
  })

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
    request.mockClear() // the page's own read on arrival is not what an uninstall sends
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
      params?.action === 'remove' ? new Promise(resolve => (finishRemove = resolve)) : { plugins: $agentPlugins.get() }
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

  it('never marks a revoked skill enabled in sharedQueryClient during optimistic update or rollback', async () => {
    const revokedTwin: SkillInfo = {
      category: 'archive',
      description: 'Revoked notice',
      enabled: false,
      name: 'twin',
      revoked: 'Revoked notice'
    }
    const cleanTwin: SkillInfo = {
      category: 'work',
      description: 'Clean twin',
      enabled: false,
      name: 'twin'
    }
    const key = skillsQueryKey(owner)
    getSkills.mockResolvedValue([revokedTwin, cleanTwin])
    sharedQueryClient.setQueryData<SkillInfo[]>(key, [revokedTwin, cleanTwin])

    let resolveToggle!: () => void
    setSkillEnabled.mockImplementationOnce(
      () =>
        new Promise<{ enabled: boolean; name: string; ok: boolean }>(resolve => {
          resolveToggle = () => resolve({ enabled: true, name: 'twin', ok: true })
        })
    )

    render(
      <QueryClientProvider client={sharedQueryClient}>
        <MemoryRouter>
          <AgentCollectionPage collection="skills" owner={owner} />
        </MemoryRouter>
      </QueryClientProvider>
    )

    const switches = await screen.findAllByRole('switch')
    fireEvent.click(switches[1])
    await waitFor(() => expect(setSkillEnabled).toHaveBeenCalledWith('twin', true, owner))

    const optimistic = sharedQueryClient.getQueryData<SkillInfo[]>(key)!
    expect(optimistic[0].enabled).toBe(false)
    expect(optimistic[1].enabled).toBe(true)

    resolveToggle()
    sharedQueryClient.removeQueries({ queryKey: key })
  })
})
