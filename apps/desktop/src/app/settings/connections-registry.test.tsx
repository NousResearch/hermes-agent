import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { ConfirmHost } from '@/components/confirm-host'
import type { DesktopConnectionsRegistry } from '@/global'
import { en } from '@/i18n/en'
import { settleConfirm } from '@/store/confirm'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { _resetFleetRosterForTests, refreshFleetRoster } from '@/store/fleet-roster'
import {
  $machineUpdateRuns,
  beginMachineUpdate,
  failMachineUpdate,
  followMachineUpdate,
  stopMachineUpdateFollowing
} from '@/store/machine-update-progress'
import { $machineVersions } from '@/store/machine-versions'
import { $notifications } from '@/store/notifications'
import { $connection, setGatewayState } from '@/store/session'
import { $shellChoice } from '@/store/shell-variant'
import { $updateOverlayOpen, $updateRunningWork } from '@/store/updates'
import { deferred } from '@/test/deferred'

import { connectionTargetKey } from '../../../electron/connection-target'

import {
  ConnectionsRegistrySection,
  findDuplicateConnection,
  normalizeGatewayUrl,
  sshCompositeKey
} from './connections-registry'
import { machineVersionCopy } from './machine-version-copy'
import { SettingsPageHeaderActionsHost, SettingsPageHeaderSlot } from './page-header-slot'

// Each machine's own update check: Homelab is behind, This device is current.
const fleetCheck = (_force: boolean, owner?: { connectionId: null | string }) =>
  Promise.resolve({
    behind: owner?.connectionId === 'homelab' ? -1 : 0,
    can_apply: true,
    current_version: owner?.connectionId === 'homelab' ? '1.0.2' : '1.0.3',
    install_method: 'git',
    message: null,
    source_version: '1.0.3',
    update_available: owner?.connectionId === 'homelab',
    update_command: 'hermes update'
  })

const checkHermesUpdate = vi.fn(fleetCheck)

const getActionStatus = vi.fn()

vi.mock('@/api/system', async importOriginal => ({
  ...(await importOriginal<object>()),
  checkHermesUpdate: (force: boolean, owner?: { connectionId: null | string }) => checkHermesUpdate(force, owner),
  getActionStatus: (...args: unknown[]) => getActionStatus(...args),
  getUpdateReceipt: () => Promise.reject(new Error('404: none'))
}))

const list = vi.fn()
const save = vi.fn()
const remove = vi.fn()
const setLaunchMode = vi.fn()
const setPrimary = vi.fn()
const test = vi.fn()

const registry: DesktopConnectionsRegistry = {
  connections: [
    { id: 'local', kind: 'local', label: 'This device', tokenPreview: null, tokenSet: false },
    {
      authMode: 'token',
      id: 'homelab',
      kind: 'remote',
      label: 'Homelab',
      tokenPreview: '...abc123',
      tokenSet: true,
      url: 'http://homelab.lan:9119'
    }
  ],
  primary: 'local',
  secureTokenStorage: true,
  version: 2
}

beforeEach(() => {
  // The classic page; the redesign's Manage menu is covered in its own block.
  $shellChoice.set(false)
  $machineVersions.set({})
  checkHermesUpdate.mockImplementation(fleetCheck)
  $connection.set({
    baseUrl: 'http://homelab.lan:9119',
    connectionId: 'homelab',
    isFullscreen: false,
    logs: [],
    mode: 'remote',
    nativeOverlayWidth: 0,
    token: 'test-token',
    windowButtonPosition: null,
    wsUrl: 'ws://homelab.lan:9119/ws'
  })
  list.mockResolvedValue(registry)
  save.mockResolvedValue({ connection: registry.connections[1], ok: true, registry })
  remove.mockResolvedValue({ ok: true, registry: { ...registry, connections: [registry.connections[0]] } })
  setLaunchMode.mockResolvedValue({ ok: true, registry: { ...registry, launchMode: 'last-used' } })
  setPrimary.mockResolvedValue({ ok: true, registry: { ...registry, primary: 'homelab' } })
  test.mockResolvedValue({ ok: true, reachable: true })
  Object.defineProperty(window, 'hermesDesktop', {
    configurable: true,
    value: { connections: { list, remove, save, setLaunchMode, setPrimary, test } }
  })
})

afterEach(() => {
  cleanup()
  settleConfirm(false)
  $shellChoice.set(null)
  $connection.set(null)
  vi.clearAllMocks()
})

describe('ConnectionsRegistrySection', () => {
  it('preserves, replaces and deletes stored headers through plaintext consent without selecting a source', async () => {
    const active = $connection.get()

    const withHeaders: DesktopConnectionsRegistry = {
      ...registry,
      secureTokenStorage: false,
      connections: [registry.connections[0], { ...registry.connections[1], headerNames: ['Keep', 'Replace', 'Delete'] }]
    }

    list.mockResolvedValueOnce(withHeaders)
    save.mockRejectedValueOnce(new Error('plaintext consent required'))
    const applyConnectionConfig = vi.fn()
    const select = vi.fn()
    Object.assign(window.hermesDesktop, { applyConnectionConfig })
    Object.assign(window.hermesDesktop.connections!, { select })
    render(<ConnectionsRegistrySection />)
    fireEvent.click(await screen.findByRole('button', { name: 'Edit' }))
    const values = screen.getAllByPlaceholderText('Saved — leave blank to keep')
    fireEvent.change(values[1], { target: { value: 'new-header-secret' } })
    fireEvent.click(within(screen.getByDisplayValue('Delete').parentElement!).getByRole('button', { name: 'Remove' }))
    fireEvent.change(screen.getByPlaceholderText('Existing token ...abc123'), { target: { value: 'new-token' } })
    fireEvent.click(screen.getByText('Save connection'))
    await screen.findByText(en.settings.gateway.plainTextConfirmTitle)

    const expected = {
      id: 'homelab',
      kind: 'remote',
      label: 'Homelab',
      url: 'http://homelab.lan:9119',
      authMode: 'token',
      token: 'new-token',
      headers: { Keep: null, Replace: 'new-header-secret' }
    }

    expect(save).toHaveBeenCalledExactlyOnceWith(expected)
    fireEvent.click(screen.getByRole('button', { name: 'Save as plain text' }))
    await waitFor(() => expect(save).toHaveBeenLastCalledWith({ ...expected, allowPlainTextToken: true }))
    expect(applyConnectionConfig).not.toHaveBeenCalled()
    expect(select).not.toHaveBeenCalled()
    expect($connection.get()).toBe(active)
  })

  it('keeps stale browser sign-in out of a storage-only edit for a different URL', async () => {
    const active = $connection.get()
    const applyConnectionConfig = vi.fn()
    const saveConnectionConfig = vi.fn()
    const probeConnectionConfig = vi.fn().mockResolvedValue({ reachable: true, authMode: 'oauth', providers: [] })
    const pendingLogin = deferred<{ connected: boolean }>()
    const oauthLoginConnectionConfig = vi.fn().mockReturnValue(pendingLogin.promise)

    Object.assign(window.hermesDesktop, {
      applyConnectionConfig,
      saveConnectionConfig,
      probeConnectionConfig,
      oauthLoginConnectionConfig
    })
    render(<ConnectionsRegistrySection />)
    fireEvent.click(await screen.findByText('Add connection'))
    fireEvent.change(screen.getByPlaceholderText('Homelab'), { target: { value: 'New gateway' } })
    const url = screen.getByPlaceholderText('http://homelab.lan:9119')
    fireEvent.change(url, { target: { value: 'https://a.example' } })
    fireEvent.click(screen.getByRole('button', { name: /^(OAuth|Sign in)$/ }))
    fireEvent.click(await screen.findByRole('button', { name: /Sign in with/ }))
    await waitFor(() =>
      expect(oauthLoginConnectionConfig).toHaveBeenCalledWith('https://a.example', {
        connectionId: null,
        label: 'New gateway',
        // The draft's kind/authMode ride along: they gate the pre-save cookie
        // jar in oauth-partition.ts (a cookie-auth remote earns its own jar).
        authMode: 'oauth',
        kind: 'remote'
      })
    )
    fireEvent.change(url, { target: { value: 'https://b.example' } })
    await act(async (): Promise<void> => pendingLogin.resolve({ connected: true }))
    expect(screen.queryByText('Signed in')).toBeNull()
    fireEvent.click(screen.getByText('Save connection'))
    await waitFor(() =>
      expect(save).toHaveBeenCalledWith({
        kind: 'remote',
        label: 'New gateway',
        url: 'https://b.example',
        authMode: 'oauth',
        headers: {}
      })
    )
    expect(applyConnectionConfig).not.toHaveBeenCalled()
    expect(saveConnectionConfig).not.toHaveBeenCalled()
    expect($connection.get()).toBe(active)
  })

  it('refreshes a cached roster immediately after a successful connection test', async () => {
    _resetFleetRosterForTests()
    const getAgentRoster = vi.fn().mockResolvedValue({ agents: [], sources: [] })
    Object.assign(window.hermesDesktop!, { getAgentRoster })

    try {
      await refreshFleetRoster()
      render(<ConnectionsRegistrySection />)
      await screen.findByText('Homelab')
      fireEvent.click(screen.getAllByRole('button', { name: /^test$/i })[0])
      await waitFor(() => expect(getAgentRoster).toHaveBeenCalledTimes(2))
    } finally {
      _resetFleetRosterForTests()
    }
  })
  it('opens the add-connection editor and saves with a required label', async () => {
    render(<ConnectionsRegistrySection />)

    await waitFor(() => expect(screen.getByText('Homelab')).toBeTruthy())
    fireEvent.click(screen.getByText('Add connection'))

    // Save is disabled until a label is present.
    const saveButton = screen.getByText('Save connection').closest('button')!
    expect(saveButton.disabled).toBe(true)

    fireEvent.change(screen.getByPlaceholderText('Homelab'), { target: { value: 'Spark box' } })
    fireEvent.change(screen.getByPlaceholderText('http://homelab.lan:9119'), {
      target: { value: 'http://spark.lan:9119' }
    })
    expect(saveButton.disabled).toBe(false)
    fireEvent.click(saveButton)

    await waitFor(() => expect(save).toHaveBeenCalledTimes(1))
    expect(save.mock.calls[0][0]).toMatchObject({
      kind: 'remote',
      label: 'Spark box',
      url: 'http://spark.lan:9119'
    })
  })

  it('signs a hand-registered Cloud connection in and saves it as oauth (#89529)', async () => {
    const oauthLoginConnectionConfig = vi.fn().mockResolvedValue({ connected: true, ok: true })
    Object.assign(window.hermesDesktop!, { oauthLoginConnectionConfig })

    render(<ConnectionsRegistrySection />)

    await screen.findByText('Homelab')
    fireEvent.click(screen.getByText('Add connection'))
    fireEvent.click(screen.getByRole('button', { name: 'Hermes Cloud' }))
    fireEvent.change(screen.getByPlaceholderText('Homelab'), { target: { value: 'Team cloud' } })
    fireEvent.change(screen.getByPlaceholderText('http://homelab.lan:9119'), {
      target: { value: 'https://team.hermes.cloud' }
    })

    // Cloud never takes a pasted token: no token box, a sign-in button instead.
    expect(screen.queryByPlaceholderText('Paste session token')).toBeNull()
    fireEvent.click(await screen.findByRole('button', { name: /sign in/i }))
    // The draft identity rides along (#99989): a pre-save sign-in must name the
    // connection whose jar the login writes into — connectionId null (unset draft)
    // plus the draft label here. The kind/authMode matter just as much: a CLOUD
    // draft must sign in on the legacy shared portal jar, which is the jar the
    // saved cloud entry reads — never a private per-connection jar.
    await waitFor(() =>
      expect(oauthLoginConnectionConfig).toHaveBeenCalledWith('https://team.hermes.cloud', {
        connectionId: null,
        label: 'Team cloud',
        authMode: 'oauth',
        kind: 'cloud'
      })
    )

    fireEvent.click(screen.getByText('Save connection').closest('button')!)

    await waitFor(() => expect(save).toHaveBeenCalledTimes(1))
    expect(save.mock.calls[0][0]).toMatchObject({
      authMode: 'oauth',
      kind: 'cloud',
      label: 'Team cloud',
      url: 'https://team.hermes.cloud'
    })
    expect(save.mock.calls[0][0].token).toBeUndefined()
  })

  it('saves a custom remote Hermes path for SSH connections', async () => {
    render(<ConnectionsRegistrySection />)

    await waitFor(() => expect(screen.getByText('Homelab')).toBeTruthy())
    fireEvent.click(screen.getByText('Add connection'))
    fireEvent.click(screen.getByRole('button', { name: 'SSH' }))
    fireEvent.change(screen.getByPlaceholderText('Homelab'), { target: { value: 'Build host' } })
    fireEvent.change(screen.getByPlaceholderText('user@host:22'), { target: { value: 'dev@build.test:2222' } })
    fireEvent.change(screen.getByPlaceholderText('auto-detect'), {
      target: { value: '/opt/hermes/bin/hermes' }
    })
    fireEvent.click(screen.getByText('Save connection').closest('button')!)

    await waitFor(() => expect(save).toHaveBeenCalledTimes(1))
    expect(save.mock.calls[0][0]).toMatchObject({
      host: 'dev@build.test:2222',
      kind: 'ssh',
      label: 'Build host',
      remoteHermesPath: '/opt/hermes/bin/hermes'
    })
  })

  it('clears a saved remote Hermes path back to auto-detect', async () => {
    const sshRegistry: DesktopConnectionsRegistry = {
      ...registry,
      connections: [
        registry.connections[0],
        {
          host: 'build.test',
          id: 'build-host',
          kind: 'ssh',
          label: 'Build host',
          remoteHermesPath: '/opt/hermes/bin/hermes',
          tokenPreview: null,
          tokenSet: false,
          user: 'dev'
        }
      ]
    }

    list.mockResolvedValueOnce(sshRegistry)
    render(<ConnectionsRegistrySection />)

    await screen.findByText('Build host')
    fireEvent.click(screen.getByRole('button', { name: 'Edit' }))
    const pathInput = screen.getByPlaceholderText('auto-detect') as HTMLInputElement
    expect(pathInput.value).toBe('/opt/hermes/bin/hermes')
    fireEvent.change(pathInput, { target: { value: '   ' } })
    fireEvent.click(screen.getByText('Save connection').closest('button')!)

    await waitFor(() => expect(save).toHaveBeenCalledTimes(1))
    expect(save.mock.calls[0][0]).toMatchObject({ id: 'build-host', remoteHermesPath: '' })
  })

  it('toggles Allow agent tools on an SSH connection and shows Agent tools on the saved row', async () => {
    const sshRegistry: DesktopConnectionsRegistry = {
      ...registry,
      connections: [
        registry.connections[0],
        {
          agentExec: true,
          host: 'rtx.ts.net',
          id: 'rtx',
          kind: 'ssh',
          label: 'RTX Box',
          tokenPreview: null,
          tokenSet: false,
          user: 'dev'
        }
      ]
    }

    list.mockResolvedValueOnce(sshRegistry)
    render(<ConnectionsRegistrySection />)

    await screen.findByText('RTX Box')
    expect(screen.getByText(/Agent tools/)).toBeTruthy()

    fireEvent.click(screen.getByRole('button', { name: 'Edit' }))
    const toggle = screen.getByRole('switch', { name: 'Allow agent tools' })
    expect(toggle.getAttribute('aria-checked')).toBe('true')
    fireEvent.click(toggle)
    fireEvent.click(screen.getByText('Save connection').closest('button')!)

    await waitFor(() => expect(save).toHaveBeenCalledTimes(1))
    expect(save.mock.calls[0][0]).toMatchObject({ agentExec: false, id: 'rtx' })
  })

  it('offers the Portal picker instead of Local or a dashboard URL when adding a Cloud agent on Light', async () => {
    list.mockResolvedValue({ ...registry, primary: 'homelab', connections: [registry.connections[1]] })
    const cloud = { status: async () => ({ signedIn: true }), discover: async () => ({ agents: [] }) }
    Object.assign(window.hermesDesktop!, { remoteOnlyBackend: true, cloud })
    render(<ConnectionsRegistrySection />)
    fireEvent.click(await screen.findByText('Add connection'))
    expect(screen.queryByRole('button', { name: 'Local' })).toBeNull()
    fireEvent.click(screen.getByRole('button', { name: 'Hermes Cloud' }))
    fireEvent.click(screen.getByRole('button', { name: 'Sign in with Nous Portal' }))
    expect(await screen.findByText('No cloud machines yet')).toBeTruthy()
    expect(screen.queryByPlaceholderText('http://homelab.lan:9119')).toBeNull()
    expect(save).not.toHaveBeenCalled()
  })

  it('shows Agent tools only on a tool-only SSH machine row', async () => {
    const sshRegistry: DesktopConnectionsRegistry = {
      ...registry,
      connections: [
        registry.connections[0],
        {
          agentExec: true,
          agentToolsOnly: true,
          host: 'hass.lan',
          id: 'hass',
          kind: 'ssh',
          label: 'Home Assistant',
          tokenPreview: null,
          tokenSet: false
        }
      ]
    }

    list.mockResolvedValueOnce(sshRegistry)
    render(<ConnectionsRegistrySection />)

    await screen.findByText('Home Assistant')
    expect(screen.getByText('Agent tools only')).toBeTruthy()
    expect(checkHermesUpdate.mock.calls.some(([, owner]) => owner?.connectionId === 'hass')).toBe(false)
  })

  it('disables Local on create while the managed entry exists', async () => {
    render(<ConnectionsRegistrySection />)

    await waitFor(() => expect(screen.getByText('Homelab')).toBeTruthy())
    fireEvent.click(screen.getByText('Add connection'))

    const localKind = screen.getByRole('button', { name: 'Local' }) as HTMLButtonElement
    expect(localKind.disabled).toBe(true)
  })

  it('rejects a duplicate gateway URL in the save path with an inline error', async () => {
    render(<ConnectionsRegistrySection />)

    await waitFor(() => expect(screen.getByText('Homelab')).toBeTruthy())
    fireEvent.click(screen.getByText('Add connection'))

    fireEvent.change(screen.getByPlaceholderText('Homelab'), { target: { value: 'Homelab twin' } })
    // Same URL modulo case + trailing slash: normalized-dupe of the existing entry.
    fireEvent.change(screen.getByPlaceholderText('http://homelab.lan:9119'), {
      target: { value: 'HTTP://HOMELAB.LAN:9119/' }
    })
    fireEvent.click(screen.getByText('Save connection').closest('button')!)

    await waitFor(() => expect(screen.getByText(en.settings.connections.duplicateUrl('Homelab'))).toBeTruthy())
    expect(save).not.toHaveBeenCalled()
  })

  it('keeps the primary fallback configurable while last-used restore is enabled', async () => {
    list.mockResolvedValueOnce({ ...registry, launchMode: 'last-used' })
    render(<ConnectionsRegistrySection />)

    await waitFor(() => expect(screen.getByText('Homelab')).toBeTruthy())
    const makePrimary = screen.getByText('Make primary').closest('button')!

    expect(makePrimary.disabled).toBe(false)
    fireEvent.click(makePrimary)

    await waitFor(() => expect(setPrimary).toHaveBeenCalledWith('homelab'))
  })

  it('lets users opt into restoring the last-used source', async () => {
    render(<ConnectionsRegistrySection />)

    fireEvent.click(await screen.findByRole('switch', { name: en.settings.connections.launchModeTitle }))

    await waitFor(() => expect(setLaunchMode).toHaveBeenCalledWith('last-used'))
  })

  it('offers the launch preference even for a single source', async () => {
    // A local-only registry is the drift state from #90174, and the launch
    // toggle is the control that lets a user out of it. Hiding it there left
    // hand-editing connections.json as the only recourse.
    list.mockResolvedValueOnce({ ...registry, connections: [registry.connections[0]] })

    render(<ConnectionsRegistrySection />)

    await waitFor(() => expect(list).toHaveBeenCalledTimes(1))
    expect(screen.getByRole('switch', { name: en.settings.connections.launchModeTitle })).toBeTruthy()
  })

  it('a failed SSH test shows its reason in the notice, not folded behind Details', async () => {
    const g = en.settings.gateway
    test.mockResolvedValueOnce({ error: `Tailscale SSH ${'x'.repeat(250)}`, reachable: false, sshError: 'interactive-auth' })
    render(<ConnectionsRegistrySection />)

    const [, remoteTest] = await screen.findAllByRole('button', { name: en.settings.connections.testConnection })
    fireEvent.click(remoteTest)

    await waitFor(() => expect($notifications.get()[0]?.message).toBe(g.sshErrInteractiveAuth))
  })

  it('sorts a large registry and searches names and endpoints', async () => {
    const largeRegistry: DesktopConnectionsRegistry = {
      ...registry,
      connections: [
        {
          authMode: 'token',
          id: 'zulu',
          kind: 'remote',
          label: 'Zulu',
          tokenPreview: null,
          tokenSet: false,
          url: 'https://zulu.example.test'
        },
        registry.connections[0],
        ...Array.from({ length: 6 }, (_, index) => ({
          authMode: 'token' as const,
          id: `gateway-${index}`,
          kind: 'remote' as const,
          label: index === 0 ? 'Alpha' : `Gateway ${index}`,
          tokenPreview: null,
          tokenSet: false,
          url:
            index === 4
              ? 'https://studio.example.test'
              : index === 5
                ? 'https://studio-archive.example.test'
                : `https://gateway-${index}.example.test`
        }))
      ]
    }

    list.mockResolvedValueOnce(largeRegistry)
    render(
      <div data-testid="settings-scroller" style={{ height: 400, overflowY: 'auto' }}>
        <ConnectionsRegistrySection />
      </div>
    )

    const search = await screen.findByRole('searchbox', { name: en.settings.connections.searchPlaceholder })
    const settingsScroller = screen.getByTestId('settings-scroller')
    settingsScroller.scrollTop = 200
    vi.spyOn(search, 'getBoundingClientRect')
      .mockReturnValueOnce({
        bottom: 152,
        height: 32,
        left: 0,
        right: 0,
        top: 120,
        width: 0,
        x: 0,
        y: 120,
        toJSON: () => ({})
      })
      .mockReturnValueOnce({
        bottom: 152,
        height: 32,
        left: 0,
        right: 0,
        top: 120,
        width: 0,
        x: 0,
        y: 120,
        toJSON: () => ({})
      })
      .mockReturnValueOnce({
        bottom: 152,
        height: 32,
        left: 0,
        right: 0,
        top: 120,
        width: 0,
        x: 0,
        y: 120,
        toJSON: () => ({})
      })
      .mockReturnValue({
        bottom: 182,
        height: 32,
        left: 0,
        right: 0,
        top: 150,
        width: 0,
        x: 0,
        y: 150,
        toJSON: () => ({})
      })
    const alpha = screen.getByText('Alpha')
    const zulu = screen.getByText('Zulu')
    expect(alpha.compareDocumentPosition(zulu) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()

    fireEvent.change(search, { target: { value: 'studio' } })

    expect(settingsScroller.scrollTop).toBe(200)
    expect(screen.getByText('Gateway 4')).toBeTruthy()
    expect(screen.getByText('Gateway 5')).toBeTruthy()
    expect(screen.queryByText('Alpha')).toBeNull()

    settingsScroller.scrollTop = 260
    fireEvent.change(search, { target: { value: 'studio.example' } })
    expect(settingsScroller.scrollTop).toBe(290)
    expect(screen.getByText('Gateway 4')).toBeTruthy()
    expect(screen.queryByText('Gateway 5')).toBeNull()

    fireEvent.change(search, { target: { value: '' } })
    expect(search.closest<HTMLElement>('.border-t')?.style.minHeight).toBe('')
  })
})

// HADESK-57: "Update all" updates and restarts machines, so it names every one with what happens to
// it and waits for a yes in both shells; a cancel sends nothing, and only the machines that are
// behind are updated.
describe.each([
  ['classic', false],
  ['redesign', true]
])('Update all in the %s shell', (_shell, redesign) => {
  const confirmName = redesign ? 'Update 1 machine' : en.settings.connections.updateAll
  it('names every machine and dispatches nothing until confirmed', async () => {
    $shellChoice.set(redesign)
    const updateAll = vi.fn().mockResolvedValue({ ok: true, results: [] })
    Object.assign(window.hermesDesktop.connections!, { updateAll })
    render(
      <>
        <ConnectionsRegistrySection />
        <ConfirmHost />
      </>
    )

    fireEvent.click(await screen.findByRole('button', { name: en.settings.connections.updateAll }))
    let dialog = await screen.findByRole('dialog')
    expect(within(dialog).getByText('This device')).toBeTruthy()
    expect(within(dialog).getByText('Up to date (v1.0.3)')).toBeTruthy()
    expect(within(dialog).getByText('Homelab')).toBeTruthy()
    expect(within(dialog).getByText('v1.0.2 → v1.0.3')).toBeTruthy()
    fireEvent.click(within(dialog).getByRole('button', { name: en.common.cancel }))
    await waitFor(() => expect(screen.queryByRole('dialog')).toBeNull())
    expect(updateAll).not.toHaveBeenCalled()

    fireEvent.click(screen.getByRole('button', { name: en.settings.connections.updateAll }))
    dialog = await screen.findByRole('dialog')
    expect(updateAll).not.toHaveBeenCalled()
    fireEvent.click(within(dialog).getByRole('button', { name: confirmName }))
    // Only the machines that are behind, each bound to the endpoint the dialog named: an up-to-date
    // one is left alone, a row another window adds meanwhile is not in the plan, and Electron
    // refuses a listed id since pointed elsewhere.
    await waitFor(() =>
      expect(updateAll).toHaveBeenCalledExactlyOnceWith({
        onlyTargets: [{ id: 'homelab', target: connectionTargetKey(registry.connections[1]) }]
      })
    )
  })

  it('updates nothing, and says so, when every machine is up to date', async () => {
    $shellChoice.set(redesign)
    checkHermesUpdate.mockImplementation(() =>
      Promise.resolve({
        behind: 0,
        can_apply: true,
        current_version: '1.0.3',
        install_method: 'git',
        message: null,
        source_version: '1.0.3',
        update_available: false,
        update_command: 'hermes update'
      })
    )
    const updateAll = vi.fn().mockResolvedValue({ ok: true, results: [] })
    Object.assign(window.hermesDesktop.connections!, { updateAll })
    render(
      <>
        <ConnectionsRegistrySection />
        <ConfirmHost />
      </>
    )

    fireEvent.click(await screen.findByRole('button', { name: en.settings.connections.updateAll }))

    await waitFor(() =>
      expect($notifications.get()).toContainEqual(
        // Each shell in its own words: the classic one has no "machine".
        expect.objectContaining({
          message: redesign ? 'Every machine is up to date.' : en.settings.connections.updateAllNothing
        })
      )
    )
    expect(screen.queryByRole('dialog')).toBeNull()
    expect(updateAll).not.toHaveBeenCalled()
  })

  it('never calls the fleet up to date when a machine could not be checked', async () => {
    $shellChoice.set(redesign)
    $notifications.set([])
    checkHermesUpdate.mockImplementation((force, owner) =>
      owner?.connectionId === 'homelab'
        ? Promise.reject(new Error('ECONNREFUSED'))
        : fleetCheck(force, owner)
    )
    const updateAll = vi.fn().mockResolvedValue({ ok: true, results: [] })
    Object.assign(window.hermesDesktop.connections!, { updateAll })
    render(
      <>
        <ConnectionsRegistrySection />
        <ConfirmHost />
      </>
    )

    fireEvent.click(await screen.findByRole('button', { name: en.settings.connections.updateAll }))

    await waitFor(() =>
      expect($notifications.get()).toContainEqual(
        expect.objectContaining({ message: 'Couldn’t check, so it is left as is', title: 'Homelab' })
      )
    )
    expect($notifications.get().map(note => note.message)).not.toContain(
      redesign ? 'Every machine is up to date.' : en.settings.connections.updateAllNothing
    )
    expect(updateAll).not.toHaveBeenCalled()
  })

  it('says how to update a machine that runs in a container, alone or beside one it updates', async () => {
    $shellChoice.set(redesign)
    $notifications.set([])
    const studio = { ...registry.connections[1], id: 'studio', label: 'Studio', url: 'http://studio.lan:9119' }
    const instruction = 'Runs in a container, such as Docker: pull a newer image and recreate it'
    let studioBehind = 0
    list.mockResolvedValue({ ...registry, connections: [...registry.connections, studio] })
    checkHermesUpdate.mockImplementation(async (force, owner) => ({
      ...(await fleetCheck(force, owner)),
      ...(owner?.connectionId === 'homelab' && {
        behind: null as never,
        can_apply: false,
        install_method: 'managed-runtime',
        message: 'Hermes updates are managed outside this dashboard in containerized environments.' as never,
        update_available: false
      }),
      ...(owner?.connectionId === 'studio' && { behind: studioBehind, current_version: '1.0.2' })
    }))
    const updateAll = vi.fn().mockResolvedValue({ ok: true, results: [] })
    Object.assign(window.hermesDesktop.connections!, { updateAll })
    render(
      <>
        <ConnectionsRegistrySection />
        <ConfirmHost />
      </>
    )

    fireEvent.click(await screen.findByRole('button', { name: en.settings.connections.updateAll }))
    await waitFor(() => expect($notifications.get()).not.toHaveLength(0))
    expect($notifications.get().map(({ message, title }) => ({ message, title }))).toEqual([
      { message: instruction, title: 'Homelab' }
    ])
    expect(updateAll).not.toHaveBeenCalled()

    studioBehind = 2
    fireEvent.click(screen.getByRole('button', { name: en.settings.connections.updateAll }))
    const dialog = await screen.findByRole('dialog')
    expect(within(dialog).getByText(`v1.0.2 · ${instruction}`)).toBeTruthy()
    fireEvent.click(within(dialog).getByRole('button', { name: confirmName }))
    await waitFor(() =>
      expect(updateAll).toHaveBeenCalledExactlyOnceWith({
        onlyTargets: [{ id: 'studio', target: connectionTargetKey(studio) }]
      })
    )
  })

  it('opens the update dialog when running work stopped the update of this device', async () => {
    $shellChoice.set(redesign)
    const updateAll = vi.fn().mockResolvedValue({
      ok: true,
      results: [
        {
          activeWork: [{ kind: 'chat' }],
          connectionId: 'local',
          kind: 'local',
          label: 'This device',
          ok: false,
          reason: 'active-work',
          skipped: true
        }
      ]
    })
    const apply = vi.fn()
    // This device is the one behind: each machine is asked on its own, so only its own answer counts.
    checkHermesUpdate.mockImplementation((force, owner) =>
      fleetCheck(force, { connectionId: owner?.connectionId === 'homelab' ? null : 'homelab' })
    )
    Object.assign(window.hermesDesktop, { updates: { apply, check: vi.fn() } })
    Object.assign(window.hermesDesktop.connections!, { updateAll })
    render(
      <>
        <ConnectionsRegistrySection />
        <ConfirmHost />
      </>
    )

    fireEvent.click(await screen.findByRole('button', { name: en.settings.connections.updateAll }))
    const dialog = await screen.findByRole('dialog')
    fireEvent.click(within(dialog).getByRole('button', { name: confirmName }))

    await waitFor(() => expect($updateRunningWork.get()).toHaveLength(1))
    expect($updateOverlayOpen.get()).toBe(true)
    expect($notifications.get()).toContainEqual(
      expect.objectContaining({ message: en.settings.connections.updateSkippedRunningWork, title: 'This device' })
    )
    // Asking again could answer differently, and install.
    expect(apply).not.toHaveBeenCalled()
    expect(updateAll).toHaveBeenLastCalledWith({ onlyTargets: [expect.objectContaining({ id: 'local' })] })
    $updateOverlayOpen.set(false)
    $updateRunningWork.set([])
  })

  it('says a machine pointed elsewhere after the dialog was not updated', async () => {
    $shellChoice.set(redesign)
    const updateAll = vi.fn().mockResolvedValue({
      ok: true,
      results: [
        { connectionId: 'homelab', kind: 'remote', label: 'Homelab', ok: false, reason: 'target-changed', skipped: true }
      ]
    })
    Object.assign(window.hermesDesktop.connections!, { updateAll })
    render(
      <>
        <ConnectionsRegistrySection />
        <ConfirmHost />
      </>
    )

    fireEvent.click(await screen.findByRole('button', { name: en.settings.connections.updateAll }))
    const dialog = await screen.findByRole('dialog')
    fireEvent.click(within(dialog).getByRole('button', { name: confirmName }))

    await waitFor(() =>
      expect($notifications.get()).toContainEqual(
        expect.objectContaining({
          kind: 'warning',
          message: en.settings.connections.updateSkippedTargetChanged,
          title: 'Homelab'
        })
      )
    )
  })

  // It restarts running work on every machine, so it is a destructive confirm: the redesign opens it
  // on Cancel, and Enter there sends nothing.
  it.runIf(redesign)('opens on Cancel, so a stray Enter updates nothing', async () => {
    $shellChoice.set(redesign)
    const updateAll = vi.fn().mockResolvedValue({ ok: true, results: [] })
    Object.assign(window.hermesDesktop.connections!, { updateAll })
    render(
      <>
        <ConnectionsRegistrySection />
        <ConfirmHost />
      </>
    )

    fireEvent.click(await screen.findByRole('button', { name: en.settings.connections.updateAll }))
    const cancel = within(await screen.findByRole('dialog')).getByRole('button', { name: en.common.cancel })
    // eslint-disable-next-line no-restricted-globals -- asserting real focus requires the live document
    await waitFor(() => expect(document.activeElement).toBe(cancel))
    fireEvent.keyDown(cancel, { key: 'Enter' })
    expect(updateAll).not.toHaveBeenCalled()
  })
})

describe('ConnectionsRegistrySection in the redesign', () => {
  it('keeps every per-connection action behind one ··· menu and adds a machine from the page header', async () => {
    $shellChoice.set(true)
    render(
      <SettingsPageHeaderActionsHost>
        <SettingsPageHeaderSlot />
        <ConnectionsRegistrySection />
      </SettingsPageHeaderActionsHost>
    )

    fireEvent.pointerDown(await screen.findByRole('button', { name: 'Manage: Homelab' }), { button: 0, ctrlKey: false })
    const menu = await screen.findByRole('menu')
    expect(
      within(menu)
        .getAllByRole('menuitem')
        .map(item => item.textContent)
    ).toEqual([
      en.settings.connections.testConnection,
      en.settings.connections.makePrimary,
      en.settings.connections.editConnection,
      en.settings.connections.removeConnection
    ])

    fireEvent.click(within(menu).getByRole('menuitem', { name: en.settings.connections.makePrimary }))
    await waitFor(() => expect(setPrimary).toHaveBeenCalledWith('homelab'))

    // The app-managed local entry can be tested but never edited or removed.
    fireEvent.pointerDown(screen.getByRole('button', { name: 'Manage: This device' }), { button: 0, ctrlKey: false })
    const localMenu = await screen.findByRole('menu')
    expect(within(localMenu).queryByRole('menuitem', { name: en.settings.connections.removeConnection })).toBeNull()
    fireEvent.keyDown(localMenu, { key: 'Escape' })

    fireEvent.click(screen.getByRole('button', { name: en.settings.connections.addConnection }))
    expect(await screen.findByRole('button', { name: en.settings.connections.save })).toBeTruthy()
  })
})

describe('saved connection status in the redesign', () => {
  const roster = (sources: { connectionId: string; reachable: boolean; error?: string }[], agents: string[] = []) => ({
    agents: agents.map(connectionId => ({
      connectionId,
      connectionKind: 'remote' as const,
      connectionLabel: connectionId,
      handle: 'a',
      profile: 'a'
    })),
    sources: sources.map(source => ({ ...source, kind: 'remote' as const, label: source.connectionId }))
  })

  // The row's one status, right-aligned in the action column — never a pill beside the name.
  const statusIn = (label: string) =>
    screen
      .getByText(label)
      .closest('[data-slot="settings-row"]')
      ?.querySelector<HTMLElement>('[data-slot="connection-status"]') ?? null
  const statusTextFor = (label: string) => statusIn(label)?.textContent ?? null

  afterEach(() => {
    setGatewayState('idle')
    _resetFleetRosterForTests()
  })

  it('reads the open socket for the current connection and the fleet probe for the others', async () => {
    $shellChoice.set(true)
    setGatewayState('open')

    const getAgentRoster = vi
      .fn()
      .mockResolvedValue(roster([{ connectionId: 'local', reachable: false }], ['local', 'local']))

    Object.assign(window.hermesDesktop!, { getAgentRoster })

    render(<ConnectionsRegistrySection />)
    await screen.findByText('Homelab')

    // The page asks the probe itself; the window's own connection never waits on it.
    await waitFor(() => expect(getAgentRoster).toHaveBeenCalled())
    await waitFor(() => expect(statusTextFor('This device')).toBe(en.shell.gatewayMenu.offline))
    expect(statusTextFor('Homelab')).toBe(en.shell.gatewayMenu.connected)

    // The name keeps only its one "This window" tag.
    const title = screen.getByText('Homelab').closest('[data-slot="connection-title"]') as HTMLElement
    expect(within(title).getByText(machineVersionCopy('en').thisWindow)).toBeTruthy()
    expect(within(title).queryByText(en.shell.gatewayMenu.connected)).toBeNull()

    // An unreachable connection's agent count is not known, so none is claimed.
    expect(screen.queryByText(/agents?$/)).toBeNull()
  })

  it('shows no status until the probe knows one, and counts the agents of a reachable connection', async () => {
    $shellChoice.set(true)
    setGatewayState('open')
    // The registry's primary reads in the metadata line, not as a pill beside the name.
    list.mockResolvedValue({ ...registry, primary: 'homelab' })
    const probe = deferred<ReturnType<typeof roster>>()
    Object.assign(window.hermesDesktop!, { getAgentRoster: vi.fn(() => probe.promise) })

    render(<ConnectionsRegistrySection />)
    await screen.findByText('This device')
    expect(statusTextFor('This device')).toBeNull()

    await act(async () => probe.resolve(roster([{ connectionId: 'local', reachable: true }], ['local', 'local'])))

    expect(statusTextFor('This device')).toBe(en.shell.gatewayMenu.connected)
    expect(screen.getByText(/2 agents/)).toBeTruthy()
    expect(screen.getByText(/· Primary$/)).toBeTruthy()
  })
})

describe('dedupe helpers', () => {
  it('normalizes gateway URLs (trim, trailing slashes, lowercase)', () => {
    expect(normalizeGatewayUrl(' HTTP://Homelab.LAN:9119// ')).toBe('http://homelab.lan:9119')
  })

  it('normalizes ssh composites and defaults the port', () => {
    expect(sshCompositeKey('alice@Box')).toBe('alice@box:22')
    expect(sshCompositeKey('alice@box:22')).toBe('alice@box:22')
    expect(sshCompositeKey('box:2222')).toBe('@box:2222')
    expect(sshCompositeKey('  ')).toBe('')
  })

  it('finds at most one local entry', () => {
    expect(
      findDuplicateConnection({ host: '', id: null, kind: 'local', remoteProfile: '', url: '' }, registry.connections)
    ).toMatchObject({ id: 'local' })
    // Editing the local entry itself is not a self-collision.
    expect(
      findDuplicateConnection(
        { host: '', id: 'local', kind: 'local', remoteProfile: '', url: '' },
        registry.connections
      )
    ).toBeNull()
  })

  it('keys remote/cloud dupes on the normalized URL across both kinds', () => {
    expect(
      findDuplicateConnection(
        { host: '', id: null, kind: 'cloud', remoteProfile: '', url: 'http://HOMELAB.lan:9119/' },
        registry.connections
      )
    ).toMatchObject({ id: 'homelab' })
    expect(
      findDuplicateConnection(
        { host: '', id: null, kind: 'remote', remoteProfile: '', url: 'http://other.lan:9119' },
        registry.connections
      )
    ).toBeNull()
    // Editing the entry itself is not a self-collision.
    expect(
      findDuplicateConnection(
        { host: '', id: 'homelab', kind: 'remote', remoteProfile: '', url: 'http://homelab.lan:9119' },
        registry.connections
      )
    ).toBeNull()
  })

  it('keys ssh dupes on user@host:port + remote profile', () => {
    const connections = [
      ...registry.connections,
      {
        host: 'box',
        id: 'box',
        kind: 'ssh' as const,
        label: 'Box',
        port: 22,
        remoteProfile: 'work',
        tokenPreview: null,
        tokenSet: false,
        user: 'alice'
      }
    ]

    expect(
      findDuplicateConnection(
        { host: 'alice@box:22', id: null, kind: 'ssh', remoteProfile: 'work', url: '' },
        connections
      )
    ).toMatchObject({ id: 'box' })
    // Different profile on the same host is a distinct agent source.
    expect(
      findDuplicateConnection(
        { host: 'alice@box:22', id: null, kind: 'ssh', remoteProfile: 'other', url: '' },
        connections
      )
    ).toBeNull()
  })
})

describe.each([
  ['redesign', true],
  ['classic', false]
])('a machine being updated, in the %s shell', (_shell, redesign) => {
  const copy = machineVersionCopy('en')
  const homelab = registry.connections[1]!
  const rowOf = () => screen.getByText('Homelab').closest<HTMLElement>('[data-slot="settings-row"]')!
  const button = (name: string) => within(rowOf()).getByRole('button', { name: `${name}: Homelab` })

  const show = async () => {
    $shellChoice.set(redesign)
    const view = render(
      <>
        <ConnectionsRegistrySection />
        <ConfirmHost />
      </>
    )
    await screen.findByText('Homelab')

    return view
  }

  beforeEach(() => {
    localStorage.clear()
    $connectionsRegistry.set(registry)
    getActionStatus.mockReset().mockReturnValue(new Promise(() => undefined))
  })

  afterEach(() => {
    stopMachineUpdateFollowing()
    $connectionsRegistry.set(null)
  })

  it('shows its progress in place of its description, and only while there is some', async () => {
    await show()
    expect(rowOf().querySelector('[data-slot="machine-update-line"]')).toBeNull()

    act(() => void beginMachineUpdate(homelab))

    expect(rowOf().textContent).toContain('Getting ready…')
    expect(rowOf().textContent).not.toContain('homelab.lan')
    expect(button('Updating').getAttribute('aria-disabled')).toBe('true')
  })

  it('keeps showing it while the version cannot be read', async () => {
    checkHermesUpdate.mockRejectedValue(new Error('offline'))
    await show()
    act(() => {
      beginMachineUpdate(homelab)
      $machineVersions.set({ homelab: { state: 'unknown' } })
    })

    expect(rowOf().textContent).toContain('Getting ready…')
  })

  it('a failure offers Retry, which asks before it starts again', async () => {
    const updateAll = vi.fn().mockReturnValue(new Promise(() => undefined))
    Object.assign(window.hermesDesktop.connections!, { updateAll })
    $connection.set(null)
    await show()
    act(() => failMachineUpdate(beginMachineUpdate(homelab), 'refused', 'not enough disk space'))
    expect(rowOf().textContent).toContain('Update failed: not enough disk space')

    fireEvent.click(button('Retry'))
    const dialog = await screen.findByRole('dialog')
    expect(updateAll).not.toHaveBeenCalled()
    fireEvent.click(within(dialog).getByRole('button', { name: copy.update }))

    await waitFor(() => expect(rowOf().textContent).toContain('Getting ready…'))
    expect(updateAll).toHaveBeenCalledTimes(1)
  })

  it('an unconfirmed update can be checked again without starting another', async () => {
    const updateAll = vi.fn()
    Object.assign(window.hermesDesktop.connections!, { updateAll })
    getActionStatus.mockRejectedValue(new Error('401: Unauthorized'))
    await show()
    act(() => followMachineUpdate(beginMachineUpdate(homelab), { actionId: 'a1' }))
    await waitFor(() => expect(rowOf().textContent).toContain('Sign in to see this update'))

    getActionStatus.mockClear().mockReturnValue(new Promise(() => undefined))
    fireEvent.click(button('Check again'))

    await waitFor(() => expect(getActionStatus).toHaveBeenCalledTimes(1))
    expect(rowOf().textContent).toContain('Getting ready…')
    expect(updateAll).not.toHaveBeenCalled()
  })

  it('leaving the page clears a finished update and keeps a failed one', async () => {
    const view = await show()
    getActionStatus.mockResolvedValue({ cancelled: true, exit_code: 1, lines: [], name: 'x', pid: 1, running: false })
    act(() => followMachineUpdate(beginMachineUpdate(homelab), { actionId: 'a1' }))
    await waitFor(() => expect(rowOf().textContent).toContain('Update cancelled'))
    view.unmount()
    await waitFor(() => expect($machineUpdateRuns.get()).toEqual({}))

    const again = await show()
    act(() => failMachineUpdate(beginMachineUpdate(homelab), 'refused', 'busy'))
    again.unmount()
    await Promise.resolve()
    expect($machineUpdateRuns.get().homelab?.phase).toBe('failed')
  })

  it('says each new step once to a screen reader', async () => {
    await show()
    act(() => void beginMachineUpdate(homelab))

    expect(screen.getByRole('status').textContent).toBe('Homelab: Getting ready…')
  })

  it('raises one toast for a failure and none for a start', async () => {
    $notifications.set([])
    await show()
    let runId = ''
    act(() => void (runId = beginMachineUpdate(homelab)))
    expect($notifications.get()).toEqual([])

    act(() => failMachineUpdate(runId, 'refused', 'busy'))
    expect($notifications.get().map(({ message, title }) => ({ message, title }))).toEqual([
      { message: 'Update failed: busy', title: 'Homelab' }
    ])
  })
})

describe('the button of a machine being updated', () => {
  const homelab = registry.connections[1]!

  afterEach(() => {
    stopMachineUpdateFollowing()
    $connectionsRegistry.set(null)
  })

  const showBehind = async () => {
    localStorage.clear()
    $connectionsRegistry.set(registry)
    getActionStatus.mockReset().mockReturnValue(new Promise(() => undefined))
    $shellChoice.set(true)
    render(<ConnectionsRegistrySection />)

    return screen.findByRole('button', { name: 'Update: Homelab' })
  }

  it('is the same one before and during, so it keeps the keyboard’s place', async () => {
    const button = await showBehind()
    button.focus()
    act(() => void beginMachineUpdate(homelab))

    expect(button.ownerDocument.activeElement).toBe(button)
    expect(button.textContent).toBe('Updating')
  })

  it('hands the keyboard’s place to the row’s menu when it goes', async () => {
    const button = await showBehind()
    button.focus()
    getActionStatus.mockResolvedValue({
      exit_code: 0,
      lines: [],
      name: 'hermes-update',
      pid: 1,
      receipt: { action_id: 'a1', finished_at: '2026-12-27T10:00:00Z', outcome: 'success', started_at: 'x' },
      running: false
    })
    act(() => followMachineUpdate(beginMachineUpdate(homelab), { actionId: 'a1' }))
    await screen.findByText(/^Updated/)

    expect(button.ownerDocument.activeElement?.getAttribute('aria-label')).toBe('Manage: Homelab')
  })

  it('leaves the machine under way out of Update all', async () => {
    const updateAll = vi.fn()
    Object.assign(window.hermesDesktop.connections!, { updateAll })
    await showBehind()
    act(() => void beginMachineUpdate(homelab))
    fireEvent.click(screen.getByRole('button', { name: en.settings.connections.updateAll }))
    await act(async () => void (await new Promise(resolve => setTimeout(resolve, 20))))

    expect(updateAll).not.toHaveBeenCalled()
    expect(screen.queryByRole('dialog')).toBeNull()
  })

  it('still names the machines Update all could not check', async () => {
    Object.assign(window.hermesDesktop.connections!, { updateAll: vi.fn() })
    await showBehind()
    act(() => void beginMachineUpdate(homelab))
    $notifications.set([])
    checkHermesUpdate.mockRejectedValue(new Error('ECONNREFUSED'))
    fireEvent.click(screen.getByRole('button', { name: en.settings.connections.updateAll }))

    await waitFor(() => expect($notifications.get().map(({ title }) => title)).toEqual(['This device']))
  })
})
