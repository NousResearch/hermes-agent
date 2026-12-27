import { QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

// The host tab lists installed plugins on mount; only an `install` action counts as installing.
const { requestGateway } = vi.hoisted(() => ({
  requestGateway: vi.fn(async (_method: string, _params?: Record<string, unknown>): Promise<unknown> => ({
    plugins: []
  }))
}))

vi.mock('@/app/gateway/hooks/use-gateway-request', () => ({
  useGatewayRequest: () => ({ requestGateway })
}))
vi.mock('@/hermes', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  getProfiles: async () => ({ profiles: [] })
}))

import { $pluginDecisions, $pluginRecords, dropPlugin, patchPlugin, publishPlugin } from '@/contrib/plugins-store'
import { en } from '@/i18n/en'
import { queryClient } from '@/lib/query-client'
import { $notifications } from '@/store/notifications'
import {
  $pluginInstallRequest,
  closePluginInstallRequest,
  openPluginInstallRequest
} from '@/store/plugin-install-request'
import { $activeGatewayProfile, $profiles } from '@/store/profile'
import { $connection, $gatewayState } from '@/store/session'

import { PluginsTab } from '../capabilities/plugins/plugins-tab'

import { PluginInstallModal } from './plugin-install-modal'

const probePluginRepo = vi.fn()
const installDesktopPlugin = vi.fn()

const { signIn, listServers, reloadServers } = vi.hoisted(() => ({
  signIn: vi.fn(),
  listServers: vi.fn(),
  reloadServers: vi.fn()
}))

vi.mock('@/lib/mcp-oauth-host', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  completeMcpOAuth: signIn
}))
vi.mock('@/app/capabilities/connectors/data/rpc', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  listMcpServers: listServers,
  reloadPluginServers: reloadServers
}))

const BLENDER = {
  catalogName: 'blender',
  repo: 'https://github.com/NousResearch/hermes-official-plugins#blender',
  sha: 'abec9e822a23089943dd1d476a104bf746f19f86',
  summary: 'Build and render 3D scenes in your Blender.',
  title: 'Blender'
}

const installCalls = () =>
  requestGateway.mock.calls.filter(([method, params]) => method === 'plugins.manage' && params?.action === 'install')

const installButton = () => screen.getByRole('button', { name: /^Install/ }) as HTMLButtonElement

const deferred = <T,>() => {
  let resolve!: (value: T) => void
  const promise = new Promise<T>(done => (resolve = done))

  return { promise, resolve }
}

const renderFlow = () =>
  render(
    <MemoryRouter initialEntries={['/capabilities?tab=plugins']}>
      <QueryClientProvider client={queryClient}>
        <PluginsTab profile={null} />
        <PluginInstallModal />
      </QueryClientProvider>
    </MemoryRouter>
  )

beforeEach(() => {
  vi.clearAllMocks()
  Object.defineProperty(Element.prototype, 'scrollIntoView', { configurable: true, value: vi.fn() })
  queryClient.clear()
  closePluginInstallRequest()
  $gatewayState.set('idle')
  $connection.set({ mode: 'local' } as NonNullable<ReturnType<typeof $connection.get>>)
  $activeGatewayProfile.set('default')
  $profiles.set([
    {
      has_env: false,
      is_default: true,
      model: null,
      name: 'default',
      path: '/profiles/default',
      provider: null,
      skill_count: 0
    },
    {
      display_name: 'Research Bot',
      has_env: false,
      is_default: false,
      model: null,
      name: 'research',
      path: '/profiles/research',
      provider: null,
      skill_count: 0
    }
  ])
  requestGateway.mockImplementation(async () => ({ plugins: [] }))
  probePluginRepo.mockResolvedValue({ ok: true, agent: true, agentName: 'blender', desktop: false, warnings: [] })
  vi.stubGlobal('hermesDesktop', { probePluginRepo, installDesktopPlugin })
})
afterEach(() => {
  cleanup()
  closePluginInstallRequest()
  vi.unstubAllGlobals()
})

describe('Market plugin sign-in', () => {
  const server = {
    name: 'studio',
    plugin: 'media',
    source: 'plugin',
    transport: 'http',
    enabled: true,
    url: 'https://mcp.example.org/mcp'
  }
  const challenge = 'HTTP 401 from POST https://mcp.example.org/mcp: OAuth authorization is required'
  const title = en.connectorsPage.tools.needsAuthTitle('studio')
  const authenticate = () => screen.getByRole('button', { name: en.settings.mcp.authenticate })

  async function install(error = challenge, overrides = {}) {
    listServers.mockResolvedValue({ servers: [{ ...server, ...overrides }] })
    requestGateway.mockImplementation(async (method, params) =>
      method === 'plugins.manage' && params?.action === 'install'
        ? {
            ok: true,
            enabled: true,
            plugin_name: 'media',
            activation: {
              live_now: { mcp_servers: [{ name: 'studio', connected: false, tools: [], error }] }
            }
          }
        : { plugins: [] }
    )
    render(
      <MemoryRouter>
        <PluginInstallModal />
      </MemoryRouter>
    )
    act(() => openPluginInstallRequest({ ...BLENDER, catalogName: 'media', profile: 'research' }))
    await screen.findByRole('dialog')
    fireEvent.click(installButton())
  }

  it('offers browser sign-in, then refreshes the installed profile without installing twice', async () => {
    const pending = deferred<unknown>()
    signIn.mockReturnValue(pending.promise)
    reloadServers.mockResolvedValue({ status: 'reloaded' })
    await install()
    expect(await screen.findByText(title)).toBeTruthy()
    expect(screen.getByText(/mcp.example.org/)).toBeTruthy()
    expect(signIn).not.toHaveBeenCalled()
    fireEvent.click(authenticate())
    await waitFor(() =>
      expect(signIn).toHaveBeenCalledWith(
        expect.objectContaining({
          profile: expect.objectContaining({ profile: 'research' }),
          serverName: 'studio'
        })
      )
    )
    fireEvent.click(authenticate())
    expect(signIn).toHaveBeenCalledTimes(1)
    pending.resolve({ status: 'approved', tools: [{ name: 'get_workspaces' }] })
    await waitFor(() => expect(reloadServers).toHaveBeenCalledWith(expect.objectContaining({ profile: 'research' })))
    await waitFor(() => expect($pluginInstallRequest.get()).toBeNull())
    expect(installCalls()).toHaveLength(1)
  })

  it('only notifies when an install finishes in the background', async () => {
    const pending = deferred<unknown>()
    listServers.mockReturnValueOnce(pending.promise)
    await install()
    await waitFor(() => expect(listServers).toHaveBeenCalled())
    fireEvent.click(screen.getByRole('button', { name: 'Run in background' }))
    await act(async () => pending.resolve({ servers: [server] }))
    await waitFor(() => expect($pluginInstallRequest.get()).toBeNull())
    expect(screen.queryByText(title)).toBeNull()
    expect(signIn).not.toHaveBeenCalled()
    expect($notifications.get().some(item => item.message === title)).toBe(true)
  })

  it('lets users dismiss or retry the sign-in without reinstalling', async () => {
    signIn.mockRejectedValue(new Error('Consent declined'))
    await install()
    await screen.findByText(title)
    fireEvent.click(authenticate())
    await screen.findByText('Consent declined')
    fireEvent.click(authenticate())
    await waitFor(() => expect(signIn).toHaveBeenCalledTimes(2))
    fireEvent.click(screen.getByRole('button', { name: en.common.skip }))
    expect($pluginInstallRequest.get()).toBeNull()
    expect(installCalls()).toHaveLength(1)
    expect(reloadServers).not.toHaveBeenCalled()
  })

  it('does not start OAuth after a server was replaced while the prompt was open', async () => {
    await install()
    await screen.findByText(title)
    listServers.mockResolvedValue({ servers: [{ ...server, url: 'https://other.example.org' }] })
    fireEvent.click(authenticate())
    await screen.findByRole('alert')
    expect(signIn).not.toHaveBeenCalled()
  })

  it('drops a late approval when the user dismisses the prompt', async () => {
    const pending = deferred<unknown>()
    signIn.mockReturnValue(pending.promise)
    await install()
    await screen.findByText(title)
    fireEvent.click(authenticate())
    await waitFor(() => expect(signIn).toHaveBeenCalledTimes(1))
    fireEvent.click(screen.getByRole('button', { name: en.common.cancel }))
    expect(signIn.mock.calls[0][0].cancelled()).toBe(true)
    await act(async () => pending.resolve({ status: 'approved' }))
    expect(reloadServers).not.toHaveBeenCalled()
  })

  it.each([
    ['an unrelated 401', 'HTTP 401 from https://oauth.example.org: missing API key', {}],
    ['a timeout', 'Connection timed out', {}],
    ['a manual override', challenge, { source: 'config' }],
    ['another plugin', challenge, { plugin: 'other' }],
    ['a header credential', challenge, { auth: 'header' }],
    ['an existing grant', challenge, { oauth_tokens_present: true }],
    ['a disabled server', challenge, { enabled: false }]
  ])('keeps the normal warning for %s', async (_, error, overrides) => {
    await install(error, overrides)
    await waitFor(() => expect($pluginInstallRequest.get()).toBeNull())
    expect(signIn).not.toHaveBeenCalled()
    expect($notifications.get().some(item => item.message?.includes(error))).toBe(true)
  })
})

describe('A reviewed catalog pick', () => {
  it('shows only name, one line and Verified until Advanced reveals source, version and profile', async () => {
    renderFlow()
    act(() => openPluginInstallRequest(BLENDER))

    const dialog = await screen.findByRole('dialog', { name: 'Blender' })
    expect(within(dialog).getByText('Verified')).toBeTruthy()
    expect(within(dialog).getByText(BLENDER.summary)).toBeTruthy()
    expect(within(dialog).getByText('Reviewed by Nous. Installs for Hermes and turns on right away.')).toBeTruthy()
    expect(within(dialog).queryByText(BLENDER.repo)).toBeNull()
    expect(within(dialog).queryByRole('combobox')).toBeNull()
    expect(within(dialog).queryByRole('checkbox')).toBeNull()
    expect(within(dialog).queryByRole('switch')).toBeNull()

    fireEvent.click(within(dialog).getByRole('button', { name: 'Advanced' }))

    expect(within(dialog).getByText(BLENDER.repo)).toBeTruthy()
    expect(within(dialog).getByText('Reviewed pin abec9e82')).toBeTruthy()
    expect(await within(dialog).findByText('Agent plugin · blender')).toBeTruthy()
    expect(within(dialog).getByRole('combobox', { name: en.settings.plugins.installModal.profileLabel })).toBeTruthy()
    // Contents are read-only: the package decides its halves, not a checklist.
    expect(within(dialog).queryByRole('checkbox')).toBeNull()
  })

  it('shows one loader, installs once with enable on, then closes', async () => {
    const reply = deferred<unknown>()
    requestGateway.mockImplementation(async (method, params) =>
      method === 'plugins.manage' && params?.action === 'install' ? reply.promise : { plugins: [] }
    )
    renderFlow()
    act(() => openPluginInstallRequest(BLENDER))
    await waitFor(() => expect(probePluginRepo).toHaveBeenCalled())

    fireEvent.click(installButton())

    await waitFor(() => expect(installButton().textContent).toBe('Installing…'))
    expect(installButton().disabled).toBe(true)
    expect((screen.getByRole('button', { name: 'Cancel' }) as HTMLButtonElement).disabled).toBe(true)
    fireEvent.click(installButton())
    reply.resolve({ ok: true, plugin_name: 'blender', enabled: true })

    await waitFor(() => expect($pluginInstallRequest.get()).toBeNull())
    expect(installCalls()).toHaveLength(1)
    expect(installCalls()[0]?.[1]).toMatchObject({ catalog_name: 'blender', enable: true, force: false })
  })

  it('closing a running install hides the dialog and the install still lands (HADESK-51)', async () => {
    const reply = deferred<unknown>()
    requestGateway.mockImplementation(async (method, params) =>
      method === 'plugins.manage' && params?.action === 'install' ? reply.promise : { plugins: [] }
    )
    renderFlow()
    act(() => openPluginInstallRequest(BLENDER))
    await waitFor(() => expect(probePluginRepo).toHaveBeenCalled())
    fireEvent.click(installButton())
    await waitFor(() => expect(installButton().textContent).toBe('Installing…'))

    fireEvent.keyDown(screen.getByRole('dialog', { name: 'Blender' }), { key: 'Escape' })

    await waitFor(() => expect(screen.queryByRole('dialog')).toBeNull())

    // Another pick while it runs shows the running install again instead of dropping it.
    act(() => openPluginInstallRequest({ ...BLENDER, catalogName: 'other', repo: 'https://github.com/x/other' }))
    expect(within(await screen.findByRole('dialog', { name: 'Blender' })).getByText('Installing…')).toBeTruthy()
    reply.resolve({ ok: true, plugin_name: 'blender', enabled: true })

    await waitFor(() => expect($pluginInstallRequest.get()).toBeNull())
    expect(installCalls()).toHaveLength(1)
    expect($notifications.get().some(note => note.kind === 'success')).toBe(true)
  })

  it('brings a background install back when it fails', async () => {
    const reply = deferred<unknown>()
    requestGateway.mockImplementation(async (method, params) =>
      method === 'plugins.manage' && params?.action === 'install' ? reply.promise : { plugins: [] }
    )
    renderFlow()
    act(() => openPluginInstallRequest(BLENDER))
    await waitFor(() => expect(probePluginRepo).toHaveBeenCalled())
    fireEvent.click(installButton())
    fireEvent.click(await screen.findByRole('button', { name: 'Run in background' }))
    await waitFor(() => expect(screen.queryByRole('dialog')).toBeNull())

    reply.resolve({ ok: false, error: 'Blender was not found on this computer.' })

    const dialog = await screen.findByRole('dialog', { name: 'Blender' })
    expect(within(dialog).getByRole('alert').textContent).toBe('Blender was not found on this computer.')
  })

  it('another pick never drops a background install still waiting on its inspection', async () => {
    const inspection = deferred<unknown>()
    const reply = deferred<unknown>()
    probePluginRepo.mockImplementation(async (repo: string) =>
      repo === BLENDER.repo ? inspection.promise : { ok: true, agent: true, agentName: 'other', warnings: [] }
    )
    requestGateway.mockImplementation(async (method, params) =>
      method === 'plugins.manage' && params?.action === 'install' ? reply.promise : { plugins: [] }
    )
    renderFlow()
    act(() => openPluginInstallRequest(BLENDER))
    await waitFor(() => expect(probePluginRepo).toHaveBeenCalled())
    fireEvent.click(installButton())
    fireEvent.click(await screen.findByRole('button', { name: 'Run in background' }))
    await waitFor(() => expect(screen.queryByRole('dialog')).toBeNull())

    act(() => openPluginInstallRequest({ ...BLENDER, catalogName: 'other', repo: 'https://github.com/x/other' }))
    await screen.findByRole('dialog', { name: 'Blender' })
    await act(async () => inspection.resolve({ ok: true, agent: true, agentName: 'blender', warnings: [] }))

    await waitFor(() => expect(installCalls()).toHaveLength(1))
    expect(installCalls()[0]?.[1]).toMatchObject({ catalog_name: 'blender' })
    fireEvent.click(screen.getByRole('button', { name: 'Run in background' }))
    await waitFor(() => expect(screen.queryByRole('dialog')).toBeNull())
    reply.resolve({ ok: false, error: 'Blender was not found on this computer.' })

    const dialog = await screen.findByRole('dialog', { name: 'Blender' })
    expect(within(dialog).getByRole('alert').textContent).toBe('Blender was not found on this computer.')
  })

  it('a machine switch mid-install sends nothing more to the new machine', async () => {
    const reply = deferred<unknown>()
    requestGateway.mockImplementation(async (method, params) =>
      method === 'plugins.manage' && params?.action === 'install' ? reply.promise : { plugins: [] }
    )
    renderFlow()
    act(() => openPluginInstallRequest(BLENDER))
    await waitFor(() => expect(probePluginRepo).toHaveBeenCalled())
    fireEvent.click(installButton())
    await waitFor(() => expect(installCalls()).toHaveLength(1))

    act(() =>
      $connection.set({ mode: 'local', connectionId: 'other' } as NonNullable<ReturnType<typeof $connection.get>>)
    )
    const switchedAt = requestGateway.mock.calls.length
    reply.resolve({ ok: true, plugin_name: 'blender', enabled: true })

    // The install landed on the machine it started on; the inventory refresh after it is not sent to the new one.
    await waitFor(() => expect($pluginInstallRequest.get()).toBeNull())
    expect(requestGateway.mock.calls.slice(switchedAt)).toEqual([])
  })

  it('a machine switch never brings a background install to the front', async () => {
    const reply = deferred<unknown>()
    requestGateway.mockImplementation(async (method, params) =>
      method === 'plugins.manage' && params?.action === 'install' ? reply.promise : { plugins: [] }
    )
    renderFlow()
    act(() => openPluginInstallRequest(BLENDER))
    await waitFor(() => expect(probePluginRepo).toHaveBeenCalled())
    fireEvent.click(installButton())
    fireEvent.click(await screen.findByRole('button', { name: 'Run in background' }))
    await waitFor(() => expect(screen.queryByRole('dialog')).toBeNull())

    act(() =>
      $connection.set({ mode: 'local', connectionId: 'other' } as NonNullable<ReturnType<typeof $connection.get>>)
    )

    // A switch closes a review in progress, not a running install: its request stays, so its finish closes the
    // dialog it owns, and the hidden install is not put back on screen on the new machine.
    expect($pluginInstallRequest.get()).toMatchObject({ repo: BLENDER.repo })
    expect(screen.queryByRole('dialog')).toBeNull()

    reply.resolve({ ok: true, plugin_name: 'blender', enabled: true })
    await waitFor(() => expect($pluginInstallRequest.get()).toBeNull())
  })

  it('reads the repository at its reviewed pin, not the default branch', async () => {
    renderFlow()
    act(() => openPluginInstallRequest(BLENDER))

    await waitFor(() => expect(probePluginRepo).toHaveBeenCalledWith({ identifier: BLENDER.repo, ref: BLENDER.sha }))
  })

  it('waits under the loader for an inspection still running, then installs once', async () => {
    const probe = deferred<unknown>()
    probePluginRepo.mockReturnValue(probe.promise)
    requestGateway.mockImplementation(async (method, params) =>
      method === 'plugins.manage' && params?.action === 'install'
        ? { ok: true, plugin_name: 'blender' }
        : { plugins: [] }
    )
    renderFlow()
    act(() => openPluginInstallRequest(BLENDER))
    await screen.findByRole('dialog', { name: 'Blender' })

    fireEvent.click(installButton())
    await waitFor(() => expect(installButton().textContent).toBe('Installing…'))
    expect(installCalls()).toHaveLength(0)

    probe.resolve({ ok: true, agent: true, agentName: 'blender', desktop: false, warnings: [] })

    await waitFor(() => expect($pluginInstallRequest.get()).toBeNull())
    expect(installCalls()).toHaveLength(1)
  })

  it('installs into the profile picked under Advanced', async () => {
    requestGateway.mockImplementation(async (method, params) =>
      method === 'plugins.manage' && params?.action === 'install'
        ? { ok: true, plugin_name: 'blender' }
        : { plugins: [] }
    )
    renderFlow()
    act(() => openPluginInstallRequest(BLENDER))
    fireEvent.click(await screen.findByRole('button', { name: 'Advanced' }))
    fireEvent.click(screen.getByRole('combobox', { name: en.settings.plugins.installModal.profileLabel }))
    fireEvent.click(await screen.findByRole('option', { name: 'Research Bot' }))

    expect(screen.getByText('Reviewed by Nous. Installs for Research Bot and turns on right away.')).toBeTruthy()
    fireEvent.click(installButton())

    await waitFor(() => expect(installCalls()[0]?.[1]).toMatchObject({ catalog_name: 'blender', profile: 'research' }))
  })

  it('states a failure in one line and retries the install', async () => {
    requestGateway.mockImplementation(async (method, params) =>
      method === 'plugins.manage' && params?.action === 'install'
        ? { ok: false, error: 'Blender was not found on this computer.' }
        : { plugins: [] }
    )
    renderFlow()
    act(() => openPluginInstallRequest(BLENDER))
    await waitFor(() => expect(probePluginRepo).toHaveBeenCalled())
    fireEvent.click(installButton())

    expect((await screen.findByRole('alert')).textContent).toBe('Blender was not found on this computer.')
    expect($pluginInstallRequest.get()).not.toBeNull()

    fireEvent.click(screen.getByRole('button', { name: 'Retry' }))

    await waitFor(() => expect(installCalls()).toHaveLength(2))
  })

  it('a desktop-only pick hands Electron its catalog entry, and a refusal shows Force reinstall', async () => {
    // Accent Picker: the card had no installed state, so a second Install stopped at "already exists"
    // with Force hidden behind a collapsed Advanced (a catalog pick never offered Force at all).
    const ACCENT = {
      ...BLENDER,
      catalogName: 'accent-picker',
      repo: `${BLENDER.repo.split('#')[0]}#accent-picker`,
      title: 'Accent Picker'
    }

    probePluginRepo.mockResolvedValue({
      ok: true,
      agent: false,
      desktop: true,
      desktopName: 'accent-picker',
      warnings: []
    })
    installDesktopPlugin.mockResolvedValue({
      ok: false,
      exists: true,
      error: "Desktop plugin 'accent-picker' already exists. Enable force reinstall to replace it."
    })
    renderFlow()
    act(() => openPluginInstallRequest(ACCENT))
    const dialog = await screen.findByRole('dialog', { name: 'Accent Picker' })
    await waitFor(() => expect(probePluginRepo).toHaveBeenCalled())
    fireEvent.click(installButton())

    await waitFor(() =>
      expect(installDesktopPlugin).toHaveBeenCalledWith(
        expect.objectContaining({ catalogName: 'accent-picker', sha: ACCENT.sha })
      )
    )
    expect((await within(dialog).findByRole('alert')).textContent).toContain('already exists')
    const force = within(dialog).getByRole('switch')
    fireEvent.click(force)
    installDesktopPlugin.mockResolvedValue({ ok: true, pluginName: 'accent-picker' })
    fireEvent.click(screen.getByRole('button', { name: 'Retry' }))

    await waitFor(() => expect(installDesktopPlugin).toHaveBeenLastCalledWith(expect.objectContaining({ force: true })))
  })

  it('a refusal Force cannot fix offers no Force', async () => {
    const ACCENT = {
      ...BLENDER,
      catalogName: 'accent-picker',
      repo: `${BLENDER.repo.split('#')[0]}#accent-picker`,
      title: 'Accent Picker'
    }

    probePluginRepo.mockResolvedValue({
      ok: true,
      agent: false,
      desktop: true,
      desktopName: 'accent-picker',
      warnings: []
    })
    installDesktopPlugin.mockResolvedValue({ ok: false, error: 'git clone failed: network unreachable' })
    renderFlow()
    act(() => openPluginInstallRequest(ACCENT))
    const dialog = await screen.findByRole('dialog', { name: 'Accent Picker' })
    await waitFor(() => expect(probePluginRepo).toHaveBeenCalled())
    fireEvent.click(installButton())

    expect((await within(dialog).findByRole('alert')).textContent).toContain('network unreachable')
    // Advanced stays as it was; opened, it still holds no Force switch.
    expect(within(dialog).queryByText('Source code')).toBeNull()
    fireEvent.click(within(dialog).getByRole('button', { name: 'Advanced' }))
    expect(within(dialog).getByText('Source code')).toBeTruthy()
    expect(within(dialog).queryByRole('switch')).toBeNull()
  })
})

describe('A raw git URL', () => {
  it.each(['local', 'remote'] as const)(
    'opens repository entry, then the same dialog marked Unverified with its details open (%s)',
    async mode => {
      $connection.set({ mode } as NonNullable<ReturnType<typeof $connection.get>>)
      probePluginRepo.mockResolvedValue({ ok: true, agent: true, agentName: 'plugin', desktop: false, warnings: [] })
      renderFlow()
      fireEvent.click(screen.getByRole('button', { name: 'Install from Git' }))
      const input = await screen.findByRole('textbox', { name: 'Repository' })
      const review = screen.getByRole('button', { name: 'Review repository' })
      expect((review as HTMLButtonElement).disabled).toBe(true)
      fireEvent.change(input, { target: { value: '   ' } })
      fireEvent.submit(input.closest('form')!)
      expect(probePluginRepo).not.toHaveBeenCalled()
      fireEvent.change(input, { target: { value: 'https://github.com/example/plugin' } })
      fireEvent.click(review)
      await waitFor(() =>
        expect(probePluginRepo).toHaveBeenCalledWith({ identifier: 'https://github.com/example/plugin' })
      )

      const dialog = await screen.findByRole('dialog', { name: 'plugin' })
      expect(within(dialog).getByText('Unverified')).toBeTruthy()
      expect(within(dialog).getByRole('button', { name: 'Advanced' }).getAttribute('aria-expanded')).toBe('true')
      expect(within(dialog).getByText('https://github.com/example/plugin')).toBeTruthy()
      expect(within(dialog).getByText('This package includes')).toBeTruthy()
      expect(installCalls()).toHaveLength(0)
      expect(installDesktopPlugin).not.toHaveBeenCalled()
      fireEvent.click(screen.getByRole('button', { name: 'Cancel' }))
      expect($pluginInstallRequest.get()).toBeNull()
    }
  )

  it('cancels repository entry and starts fresh when reopened', async () => {
    renderFlow()
    fireEvent.click(screen.getByRole('button', { name: 'Install from Git' }))
    fireEvent.change(await screen.findByRole('textbox', { name: 'Repository' }), { target: { value: 'unfinished' } })
    fireEvent.click(screen.getByRole('button', { name: 'Cancel' }))
    expect($pluginInstallRequest.get()).toBeNull()
    fireEvent.click(screen.getByRole('button', { name: 'Install from Git' }))
    expect(((await screen.findByRole('textbox', { name: 'Repository' })) as HTMLInputElement).value).toBe('')
    expect(probePluginRepo).not.toHaveBeenCalled()
    expect(installDesktopPlugin).not.toHaveBeenCalled()
  })

  it('installs only once its contents are on screen, and keeps the security warning in view', async () => {
    const probe = deferred<unknown>()
    probePluginRepo.mockReturnValue(probe.promise)
    renderFlow()
    act(() => openPluginInstallRequest({ repo: 'http://example.test/plugin' }))
    await screen.findByText('Inspecting repository…')
    expect(installButton().disabled).toBe(true)

    probe.resolve({ ok: true, agent: true, agentName: 'plugin', desktop: false, warnings: [], insecure: true })

    await waitFor(() => expect(installButton().disabled).toBe(false))
    expect(screen.getByText(/insecure or local scheme/)).toBeTruthy()
    fireEvent.click(screen.getByRole('button', { name: 'Advanced' }))
    expect(screen.getByText(/insecure or local scheme/)).toBeTruthy()
  })

  it('keeps a legacy deep link to the half it names, read-only and without auto-install', async () => {
    probePluginRepo.mockResolvedValue({ ok: true, agent: true, agentName: 'plugin', desktop: true, warnings: [] })
    renderFlow()
    act(() => openPluginInstallRequest({ repo: 'https://github.com/example/plugin', legacyHint: 'desktop' }))
    expect(await screen.findByText(/^Desktop UI/)).toBeTruthy()
    expect(screen.queryByText(/^Agent plugin/)).toBeNull()
    expect(screen.queryByRole('checkbox')).toBeNull()
    expect(screen.queryByRole('textbox', { name: 'Repository' })).toBeNull()
    expect(probePluginRepo).toHaveBeenCalledTimes(1)
    expect(installCalls()).toHaveLength(0)
    expect(installDesktopPlugin).not.toHaveBeenCalled()
  })

  it('pins a custom install to a full commit SHA and refuses anything shorter', async () => {
    probePluginRepo.mockImplementation(async ({ ref }) => ({
      ok: true, agent: true, agentName: 'plugin', desktop: false, warnings: [], sha: ref || 'a'.repeat(40)
    }))
    requestGateway.mockImplementation(async method =>
      method === 'plugins.manage' ? { ok: true, plugin_name: 'plugin', plugins: [] } : { plugins: [] }
    )
    renderFlow()
    act(() => openPluginInstallRequest({ repo: 'https://github.com/example/plugin' }))
    const pin = await screen.findByRole('textbox', { name: 'Pin to commit (optional)' })
    await waitFor(() => expect(installButton().disabled).toBe(false))
    fireEvent.change(pin, { target: { value: 'main' } })
    expect(installButton().disabled).toBe(true)
    const sha = 'ABCDEF0123456789abcdef0123456789abcdef01'
    fireEvent.change(pin, { target: { value: ` ${sha} ` } })
    await waitFor(() => expect(installButton().disabled).toBe(false))
    expect(probePluginRepo).toHaveBeenLastCalledWith({ identifier: 'https://github.com/example/plugin', ref: sha.toLowerCase() })
    fireEvent.click(installButton())
    await waitFor(() => expect(installCalls()[0]?.[1]).toMatchObject({ enable: true, ref: sha.toLowerCase() }))
  })
})

describe('Unified package desktop half on a local backend', () => {
  const alreadyExists = "Plugin 'pkg' already exists. Use force reinstall to replace it."
  const reconcileDesktopPlugins = vi.fn(async (): Promise<string[]> => [])

  const installHybrid = async (mode: 'local' | 'remote') => {
    $connection.set({ mode } as NonNullable<ReturnType<typeof $connection.get>>)
    probePluginRepo.mockResolvedValue({ ok: true, agent: true, agentName: 'pkg', desktop: true, warnings: [] })
    requestGateway.mockImplementation(async (method, params) =>
      method === 'plugins.manage' && params?.action === 'install'
        ? { ok: false, error: alreadyExists }
        : { plugins: [] }
    )
    installDesktopPlugin.mockResolvedValue({ ok: true, pluginName: 'pkg' })
    vi.stubGlobal('hermesDesktop', { installDesktopPlugin, probePluginRepo, reconcileDesktopPlugins })
    renderFlow()
    act(() => openPluginInstallRequest({ repo: 'https://github.com/example/pkg' }))
    expect(await screen.findByText('This package includes')).toBeTruthy()
    await waitFor(() => expect(installButton().disabled).toBe(false))
    fireEvent.click(installButton())
    await waitFor(() => expect(installCalls()).toHaveLength(1))
    expect(await screen.findByText(alreadyExists)).toBeTruthy()
  }

  it('never clones the desktop half standalone when the agent install is refused', async () => {
    // A no-Force retry of a package already on disk: the backend refuses the
    // agent half, and the desktop half is still served from that package.
    // Cloning it separately here is what left desktop-plugins/<git-name>/
    // beside the package copy (#100412).
    await installHybrid('local')

    expect(reconcileDesktopPlugins).toHaveBeenCalled()
    expect(installDesktopPlugin).not.toHaveBeenCalled()
  })

  it('holds both halves to the commit Electron inspected', async () => {
    const reviewed = '0123456789abcdef0123456789abcdef01234567'
    $connection.set({ mode: 'remote' } as NonNullable<ReturnType<typeof $connection.get>>)
    probePluginRepo.mockResolvedValue({
      ok: true,
      agent: true,
      agentName: 'pkg',
      desktop: true,
      sha: reviewed,
      warnings: []
    })
    requestGateway.mockImplementation(async (method, params) =>
      method === 'plugins.manage' && params?.action === 'install' ? { ok: true, plugin_name: 'pkg' } : { plugins: [] }
    )
    installDesktopPlugin.mockResolvedValue({ ok: true, pluginName: 'pkg' })
    vi.stubGlobal('hermesDesktop', { installDesktopPlugin, probePluginRepo, reconcileDesktopPlugins })
    renderFlow()
    act(() => openPluginInstallRequest({ repo: 'https://github.com/example/pkg' }))
    expect(await screen.findByText('This package includes')).toBeTruthy()
    await waitFor(() => expect(installButton().disabled).toBe(false))
    fireEvent.click(installButton())

    await waitFor(() => expect(installDesktopPlugin).toHaveBeenCalled())
    expect(installCalls()[0]?.[1]).toMatchObject({ action: 'install', inspected_sha: reviewed })
    expect(installDesktopPlugin).toHaveBeenCalledWith({
      identifier: 'https://github.com/example/pkg',
      force: false,
      sha: reviewed
    })
  })

  it('still clones the desktop half for a remote backend', async () => {
    // A remote backend's plugins/ folder is unreadable from this machine, so
    // the separate clone remains the only door for its desktop half.
    await installHybrid('remote')

    expect(installDesktopPlugin).toHaveBeenCalledWith({ identifier: 'https://github.com/example/pkg', force: false })
    expect(reconcileDesktopPlugins).not.toHaveBeenCalled()
  })

  it('offers no Force for a desktop half refused as installed once the agent half went in', async () => {
    // Force reinstalls both halves: offered here, it would replace the agent plugin just installed.
    $connection.set({ mode: 'remote' } as NonNullable<ReturnType<typeof $connection.get>>)
    probePluginRepo.mockResolvedValue({ ok: true, agent: true, agentName: 'pkg', desktop: true, warnings: [] })
    requestGateway.mockImplementation(async (method, params) =>
      method === 'plugins.manage' && params?.action === 'install' ? { ok: true, plugin_name: 'pkg' } : { plugins: [] }
    )
    installDesktopPlugin.mockResolvedValue({ ok: false, exists: true, error: "Desktop plugin 'pkg' already exists." })
    vi.stubGlobal('hermesDesktop', { installDesktopPlugin, probePluginRepo, reconcileDesktopPlugins })
    renderFlow()
    act(() =>
      openPluginInstallRequest({ ...BLENDER, catalogName: 'pkg', repo: 'https://github.com/example/pkg', title: 'Pkg' })
    )
    const dialog = await screen.findByRole('dialog', { name: 'Pkg' })
    await waitFor(() => expect(installButton().disabled).toBe(false))
    fireEvent.click(installButton())

    expect((await within(dialog).findByRole('alert')).textContent).toContain('already exists')
    expect(installDesktopPlugin).toHaveBeenCalled()

    if (!within(dialog).queryByText('Source code')) {
      fireEvent.click(within(dialog).getByRole('button', { name: 'Advanced' }))
    }

    expect(within(dialog).getByText('Source code')).toBeTruthy()
    expect(within(dialog).queryByRole('switch')).toBeNull()
  })

  it('turns the desktop half on with the agent half: install means ready for the whole package', async () => {
    // The half lands opt-in (marker => defaultEnabled false); the install turns it on with the agent half.
    probePluginRepo.mockResolvedValue({ ok: true, agent: true, agentName: 'pkg', desktop: true, warnings: [] })
    requestGateway.mockImplementation(async (method, params) =>
      method === 'plugins.manage' && params?.action === 'install'
        ? { ok: true, plugin_name: 'pkg', enabled: true }
        : { plugins: [] }
    )
    reconcileDesktopPlugins.mockImplementation(async () => {
      publishPlugin(
        { id: 'pkg-ui', name: 'Pkg', kind: 'disk', status: 'disabled', packageName: 'pkg' },
        { activate: () => patchPlugin('pkg-ui', { status: 'loaded' }), deactivate: () => undefined }
      )

      return ['/app/desktop-plugins/pkg']
    })
    vi.stubGlobal('hermesDesktop', { installDesktopPlugin, probePluginRepo, reconcileDesktopPlugins })
    renderFlow()
    act(() => openPluginInstallRequest({ repo: 'https://github.com/example/pkg' }))
    expect(await screen.findByText('This package includes')).toBeTruthy()
    await waitFor(() => expect(installButton().disabled).toBe(false))
    fireEvent.click(installButton())

    await waitFor(() => expect($pluginRecords.get()['pkg-ui']?.status).toBe('loaded'))
    expect($pluginDecisions.get()['pkg-ui']).toBe(true)
    dropPlugin('pkg-ui')
    $pluginDecisions.set({})
  })

  it('never reports a desktop half installed when the reconcile only pruned the old copy', async () => {
    // A force reinstall whose new tree dropped its desktop entry: Electron's pass deletes
    // desktop-plugins/pkg and names it among the folders it touched.
    probePluginRepo.mockResolvedValue({ ok: true, agent: true, agentName: 'pkg', desktop: true, warnings: [] })
    requestGateway.mockImplementation(async (method, params) =>
      method === 'plugins.manage' && params?.action === 'install'
        ? { ok: true, plugin_name: 'pkg', enabled: false }
        : { plugins: [] }
    )
    reconcileDesktopPlugins.mockImplementation(async () => ['/app/desktop-plugins/pkg'])
    const desktopPluginsRoot = vi.fn(async () => '/app/desktop-plugins')
    const readDir = vi.fn(async () => ({ entries: [] }))
    vi.stubGlobal('hermesDesktop', {
      desktopPluginsRoot,
      installDesktopPlugin,
      probePluginRepo,
      readDir,
      reconcileDesktopPlugins
    })
    renderFlow()
    act(() => openPluginInstallRequest({ repo: 'https://github.com/example/pkg' }))
    expect(await screen.findByText('This package includes')).toBeTruthy()
    await waitFor(() => expect(installButton().disabled).toBe(false))
    fireEvent.click(installButton())

    expect(await screen.findByText('Desktop plugin install failed')).toBeTruthy()
    expect(readDir).toHaveBeenCalledWith('/app/desktop-plugins')
    expect(installDesktopPlugin).not.toHaveBeenCalled()
  })

  it('does not start the desktop half or offer a retry when the agent install outcome is unknown', async () => {
    $connection.set({ mode: 'remote' } as NonNullable<ReturnType<typeof $connection.get>>)
    probePluginRepo.mockResolvedValue({ ok: true, agent: true, agentName: 'pkg', desktop: true, warnings: [] })
    requestGateway.mockImplementation(async (method, params) => {
      if (method === 'plugins.manage' && params?.action === 'install') {
        throw new Error('request timed out after 120s: plugins.manage')
      }

      return { plugins: [] }
    })
    renderFlow()
    act(() => openPluginInstallRequest({ repo: 'https://github.com/example/pkg' }))
    expect(await screen.findByText('This package includes')).toBeTruthy()
    await waitFor(() => expect(installButton().disabled).toBe(false))
    fireEvent.click(installButton())

    const status = await screen.findByRole('status')
    expect(status.textContent).toContain('may still be installing')
    expect(installDesktopPlugin).not.toHaveBeenCalled()
    expect(screen.queryByRole('button', { name: 'Retry' })).toBeNull()
    expect(installButton().disabled).toBe(true)
  })

  it('reports the desktop half as failed when the reconcile refused the package it just installed', async () => {
    // A combined package whose desktop/ folder holds a symlink: the agent half installs, the reconcile
    // refuses to publish the desktop half, and the dialog must say so instead of "installed".
    const reason = 'The desktop plugin contains a symbolic link (asset.txt); it is not installed.'
    const reconcileDesktopPluginsReport = vi.fn(async () => ({ published: [], refused: [{ name: 'pkg', reason }] }))
    $notifications.set([])
    probePluginRepo.mockResolvedValue({ ok: true, agent: true, agentName: 'pkg', desktop: true, warnings: [] })
    requestGateway.mockImplementation(async (method, params) =>
      method === 'plugins.manage' && params?.action === 'install'
        ? { ok: true, plugin_name: 'pkg', enabled: false }
        : { plugins: [] }
    )
    vi.stubGlobal('hermesDesktop', {
      installDesktopPlugin,
      probePluginRepo,
      reconcileDesktopPlugins,
      reconcileDesktopPluginsReport
    })
    renderFlow()
    act(() => openPluginInstallRequest({ repo: 'https://github.com/example/pkg' }))
    expect(await screen.findByText('This package includes')).toBeTruthy()
    await waitFor(() => expect(installButton().disabled).toBe(false))
    fireEvent.click(installButton())

    expect(await screen.findByText(reason)).toBeTruthy()
    const toasts = $notifications.get().map(n => n.message)
    expect(toasts).toContain('Agent plugin pkg installed')
    expect(toasts).not.toContain('Desktop plugin pkg installed')
    expect(installDesktopPlugin).not.toHaveBeenCalled()
  })

  it('installs an agent-only catalog plugin via gateway inspection when local git is unavailable', async () => {
    const peeled = '1'.repeat(40)
    $connection.set({ mode: 'remote', url: 'https://remote.example' } as never)
    probePluginRepo.mockResolvedValue({
      ok: false,
      agent: false,
      desktop: false,
      warnings: [],
      unavailable: true,
      error: 'git is not available'
    })
    requestGateway.mockImplementation(async (method, params) => {
      if (method === 'plugins.manage' && params?.action === 'inspect') {
        return { ok: true, agent: true, agent_name: 'blender', desktop: false, sha: peeled, warnings: [] }
      }

      if (method === 'plugins.manage' && params?.action === 'install') {
        return { ok: true, plugin_name: 'blender', enabled: true }
      }

      return { plugins: [] }
    })
    vi.stubGlobal('hermesDesktop', { installDesktopPlugin, probePluginRepo })

    renderFlow()
    act(() => openPluginInstallRequest(BLENDER))
    await waitFor(() => expect(installButton().disabled).toBe(false))
    fireEvent.click(installButton())

    await waitFor(() => expect(installCalls()).toHaveLength(1))
    expect(installCalls()[0]?.[1]).toMatchObject({ catalog_name: 'blender', inspected_sha: peeled })
    expect(installDesktopPlugin).not.toHaveBeenCalled()
  })
})
