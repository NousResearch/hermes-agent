import { GatewayReauthRequiredError } from '@hermes/shared'
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest'

import { en } from '@/i18n/en'
import { installBrowserDesktopBridge } from '@/lib/browser-desktop-bridge'
import { $notifications } from '@/store/notifications'
import { $shellChoice } from '@/store/shell-variant'
import { deferred } from '@/test/deferred'
import { clearWebappSession, seedWebappSession } from '@/test/webapp-session'

// Collect the component graph before the behavioral test deadline starts.
import { GatewaySettings } from './gateway-settings'
import { SETTING_IDS, settingElementId } from './settings-manifest'

const { registry, activeId, selectConnection, notifyMock, notifyErrorMock } = vi.hoisted(() => ({
  registry: { value: null as any },
  activeId: { value: 'saved-b' },
  selectConnection: vi.fn().mockResolvedValue(undefined),
  notifyMock: vi.fn(),
  notifyErrorMock: vi.fn()
}))

// Record calls but still deliver them, so tests can assert either on the call
// or on what actually reached $notifications.
vi.mock('@/store/notifications', async importOriginal => {
  const actual = await importOriginal<any>()

  return {
    ...actual,
    notify: (...args: unknown[]) => {
      notifyMock(...args)

      return actual.notify(...args)
    },
    notifyError: (...args: unknown[]) => {
      notifyErrorMock(...args)

      return actual.notifyError(...args)
    }
  }
})

vi.mock('@nanostores/react', () => ({ useStore: (store: any) => (typeof store.get === 'function' ? store.get() : store.value) }))
vi.mock('@/store/connections', () => ({
  $connectionsRegistry: registry,
  $activeConnectionId: activeId,
  refreshConnectionsRegistry: vi.fn().mockResolvedValue(null),
  selectConnection,
  setConnectionsRegistry: vi.fn()
}))
const machineRegistry = vi.hoisted(() => ({ render: false }))

vi.mock('./connections-registry', async importOriginal => {
  const actual = await importOriginal<any>()

  return {
    ...actual,
    ConnectionsRegistrySection: (props: any) => {
      if (!machineRegistry.render) {
        return null
      }

      const Registry = actual.ConnectionsRegistrySection

      return <Registry {...props} />
    }
  }
})

// Radix Select calls scrollIntoView / pointer-capture APIs jsdom lacks.
beforeAll(() => {
  Element.prototype.scrollIntoView = vi.fn()
  Element.prototype.hasPointerCapture = vi.fn(() => false)
  Element.prototype.releasePointerCapture = vi.fn()
})

const cloudDiscover = vi.fn()
const cloudStatus = vi.fn()
const getConnectionConfig = vi.fn()
const saveConnectionConfig = vi.fn()

// This test owns the machine-level GatewaySettings contract. The managed SSH
// update section mounted below the registry has its own focused coverage
// (store/managed-updates.test.ts); keep its store subscriptions out of this
// single-purpose test.
vi.mock('./managed-updates-section', () => ({ ManagedUpdatesSection: () => null }))

const localConnection = {
  cloudOrg: '',
  envOverride: false,
  mode: 'local',
  remoteAuthMode: 'token',
  remoteOauthConnected: false,
  remoteTokenPreview: null,
  remoteTokenSet: false,
  remoteUrl: ''
}

beforeEach(() => {
  $shellChoice.set(false)
  registry.value = null
  selectConnection.mockReset().mockResolvedValue(undefined)
  getConnectionConfig.mockResolvedValue(localConnection)
  saveConnectionConfig.mockResolvedValue(localConnection)
  cloudStatus.mockResolvedValue({ portalBaseUrl: 'https://portal.nousresearch.com', signedIn: true })
  cloudDiscover.mockResolvedValue({ agents: [], org: null })
  Object.defineProperty(window, 'hermesDesktop', {
    configurable: true,
    value: {
      cloud: {
        discover: cloudDiscover,
        status: cloudStatus
      },
      getConnectionConfig,
      saveConnectionConfig
    }
  })
})

afterEach(() => {
  cleanup()
  $shellChoice.set(null)
  Reflect.deleteProperty(window, '__HERMES_AUTH_REQUIRED__')
  Reflect.deleteProperty(window, 'hermesDesktop')
  window.document.documentElement.removeAttribute('data-hermes-desktop-host')
  vi.unstubAllGlobals()
  vi.restoreAllMocks()
  vi.clearAllMocks()
  $notifications.set([])
})

describe('GatewaySettings', () => {
  it('keeps Saved connections and Advanced on the redesign overview and links Web access', async () => {
    $shellChoice.set(true)
    machineRegistry.render = true
    Object.assign(window.hermesDesktop, {
      connections: {
        list: vi.fn().mockResolvedValue({
          connections: [
            {
              authMode: 'token',
              headerNames: [],
              id: 'saved-b',
              kind: 'remote',
              label: 'Saved gateway',
              tokenSet: true,
              url: 'https://saved.example'
            }
          ],
          launchMode: 'primary',
          primary: 'saved-b',
          secureTokenStorage: true,
          version: 1
        }),
        onChanged: vi.fn(() => () => {})
      }
    })

    try {
      const { container } = render(<GatewaySettings />)

      expect(await screen.findByText('Saved connections')).toBeTruthy()
      const overview = container.querySelector('.global-settings-overview')
      expect(overview).toBeTruthy()
      expect(within(overview as HTMLElement).getByText('Saved connections')).toBeTruthy()
      expect(within(overview as HTMLElement).getByText('Advanced')).toBeTruthy()
      expect(within(overview as HTMLElement).getAllByText('Web access').length).toBeGreaterThan(0)
    } finally {
      machineRegistry.render = false
      $shellChoice.set(null)
    }
  })

  it('releases a pending save after a late probe invalidates its response', async () => {
    const saved = { ...localConnection, mode: 'remote', remoteUrl: 'https://a.example', remoteTokenSet: true }
    getConnectionConfig.mockResolvedValue(saved)
    const pendingSave = deferred<typeof saved>()
    const pendingProbe = deferred<{ reachable: boolean; authMode: string; providers: never[] }>()
    saveConnectionConfig.mockReturnValueOnce(pendingSave.promise)
    const probeConnectionConfig = vi.fn().mockReturnValue(pendingProbe.promise)

    Object.assign(window.hermesDesktop, { probeConnectionConfig })
    render(<GatewaySettings />)
    const saveButton = (await screen.findByRole('button', { name: 'Save for next restart' })) as HTMLButtonElement
    await waitFor(() => expect(probeConnectionConfig).toHaveBeenCalledWith('https://a.example'))
    fireEvent.click(saveButton)
    expect(saveConnectionConfig).toHaveBeenCalledExactlyOnceWith({
      mode: 'remote',
      remoteUrl: 'https://a.example',
      remoteAuthMode: 'token',
      remoteToken: undefined
    })
    expect(saveButton.disabled).toBe(true)
    await act(async (): Promise<void> => pendingProbe.resolve({ reachable: true, authMode: 'oauth', providers: [] }))
    await act(async (): Promise<void> => pendingSave.resolve(saved))
    expect(saveButton.disabled).toBe(false)
    expect(screen.getByRole('button', { name: /Sign in with/ })).toBeTruthy()
    expect(screen.queryByPlaceholderText('Existing token saved')).toBeNull()
  })

  it('pre-saves OAuth before login and applies the resolved auth mode without requiring a test', async () => {
    getConnectionConfig.mockResolvedValue({ ...localConnection, mode: 'remote', remoteUrl: 'https://login.example' })
    const pendingSave = deferred<void>()
    saveConnectionConfig.mockReturnValueOnce(pendingSave.promise)
    const oauthLoginConnectionConfig = vi.fn().mockResolvedValue({ connected: true })
    const applyConnectionConfig = vi.fn().mockResolvedValue(localConnection)
    const testConnectionConfig = vi.fn()
    Object.assign(window.hermesDesktop, {
      oauthLoginConnectionConfig,
      applyConnectionConfig,
      testConnectionConfig,
      probeConnectionConfig: vi.fn().mockResolvedValue({
        reachable: true,
        authMode: 'oauth',
        providers: [{ name: 'password', displayName: 'Username & Password', supportsPassword: true }]
      })
    })
    render(<GatewaySettings />)
    fireEvent.click(await screen.findByRole('button', { name: 'Sign in' }))
    expect(saveConnectionConfig).toHaveBeenCalledExactlyOnceWith({
      mode: 'remote',
      remoteAuthMode: 'oauth',
      remoteUrl: 'https://login.example'
    })
    expect(oauthLoginConnectionConfig).not.toHaveBeenCalled()
    await act(async (): Promise<void> => pendingSave.resolve())
    await screen.findByText('Signed in')
    expect(oauthLoginConnectionConfig).toHaveBeenCalledExactlyOnceWith('https://login.example')
    fireEvent.click(screen.getByRole('button', { name: 'Save and reconnect' }))
    await waitFor(() =>
      expect(applyConnectionConfig).toHaveBeenCalledExactlyOnceWith({
        mode: 'remote',
        remoteAuthMode: 'oauth',
        remoteUrl: 'https://login.example',
        remoteToken: undefined
      })
    )
    expect(testConnectionConfig).not.toHaveBeenCalled()
  })

  it('keeps a saved token when blank and requires consent before replacing it in plaintext', async () => {
    const saved = {
      ...localConnection,
      mode: 'remote',
      remoteUrl: 'https://a.example',
      remoteTokenSet: true,
      remoteTokenPreview: 'saved-preview',
      secureTokenStorage: false,
      remoteTokenPlainText: true
    }

    getConnectionConfig.mockResolvedValue(saved)
    saveConnectionConfig.mockResolvedValue(saved)
    const pendingSave = deferred<typeof saved>()
    saveConnectionConfig.mockReturnValueOnce(pendingSave.promise)
    Object.assign(window.hermesDesktop, {
      probeConnectionConfig: vi.fn().mockResolvedValue({ reachable: true, authMode: 'token', providers: [] })
    })
    render(<GatewaySettings />)
    await screen.findByPlaceholderText('Existing token saved-preview')
    fireEvent.click(screen.getByRole('button', { name: 'Save for next restart' }))
    await waitFor(() =>
      expect(saveConnectionConfig).toHaveBeenCalledExactlyOnceWith({
        mode: 'remote',
        remoteUrl: 'https://a.example',
        remoteAuthMode: 'token',
        remoteToken: undefined
      })
    )
    // Flush the save's reset and probe effects before acquiring the replacement field.
    await act(async (): Promise<void> => pendingSave.resolve(saved))
    const tokenInput = await screen.findByPlaceholderText('Existing token saved-preview')
    expect(tokenInput.isConnected, 'saved credential control must survive the refresh probe').toBe(true)
    fireEvent.change(tokenInput, { target: { value: 'replacement' } })
    fireEvent.click(screen.getByRole('button', { name: 'Save for next restart' }))
    await screen.findByText(en.settings.gateway.plainTextConfirmTitle)
    expect(saveConnectionConfig).toHaveBeenCalledTimes(1)
    fireEvent.click(screen.getByRole('button', { name: 'Save as plain text' }))
    await waitFor(() =>
      expect(saveConnectionConfig).toHaveBeenLastCalledWith({
        mode: 'remote',
        remoteUrl: 'https://a.example',
        remoteAuthMode: 'token',
        remoteToken: 'replacement',
        allowPlainTextToken: true
      })
    )
  })

  it('discards an old token test while saving the current credential-ready payload', async () => {
    getConnectionConfig.mockResolvedValue({ ...localConnection, mode: 'remote', remoteUrl: 'https://a.example' })
    const probeConnectionConfig = vi.fn().mockResolvedValue({ reachable: true, authMode: 'token', providers: [] })
    const pendingTest = deferred<{ ok: boolean; baseUrl: string }>()
    const testConnectionConfig = vi.fn().mockReturnValue(pendingTest.promise)

    Object.assign(window.hermesDesktop, { probeConnectionConfig, testConnectionConfig })
    render(<GatewaySettings />)
    const token = await screen.findByPlaceholderText('Paste session token')
    fireEvent.change(token, { target: { value: 'old-token' } })
    fireEvent.click(screen.getByRole('button', { name: 'Test remote' }))
    expect(testConnectionConfig).toHaveBeenCalledWith({
      mode: 'remote',
      remoteUrl: 'https://a.example',
      remoteAuthMode: 'token',
      remoteToken: 'old-token'
    })
    fireEvent.change(token, { target: { value: 'new-token' } })
    await act(async (): Promise<void> => pendingTest.resolve({ ok: true, baseUrl: 'https://a.example' }))
    expect(screen.queryByText('Connected to https://a.example')).toBeNull()
    fireEvent.click(screen.getByRole('button', { name: 'Save for next restart' }))
    await waitFor(() =>
      expect(saveConnectionConfig).toHaveBeenCalledWith(
        expect.objectContaining({
          mode: 'remote',
          remoteUrl: 'https://a.example',
          remoteAuthMode: 'token',
          remoteToken: 'new-token'
        })
      )
    )
  })
  it('reconnects a moved agent under its new team without replacing its saved identity or changing another default', async () => {
    const saved = {
      id: 'saved-b',
      kind: 'cloud',
      label: 'My agent',
      url: 'https://moved.example',
      authMode: 'oauth',
      org: 'old-team'
    }

    registry.value = { connections: [saved] }
    getConnectionConfig.mockResolvedValue({
      ...localConnection,
      mode: 'cloud',
      cloudOrg: 'old-team',
      remoteUrl: 'https://other.example'
    })
    const calls: string[] = []

    const oauthLogoutConnectionConfig = vi.fn(async () => {
      calls.push('logout')
    })

    const agentSignIn = vi.fn(async () => {
      calls.push('login')

      return { connected: true }
    })

    const save = vi.fn(async () => {
      calls.push('save')
    })

    // The session is now pinned to the new team (chosen in the browser).
    const discover = vi.fn().mockResolvedValue({
      agents: [{ id: 'moved', name: 'Moved agent', dashboardUrl: saved.url }],
      org: { id: 'new-team' }
    })

    Object.assign(window.hermesDesktop, {
      oauthLogoutConnectionConfig,
      connections: { save },
      cloud: { status: vi.fn().mockResolvedValue({ signedIn: true }), discover, agentSignIn }
    })
    render(<GatewaySettings embedded />)
    await screen.findByRole('button', { name: en.settings.gateway.cloudUseSaved })
    expect(screen.queryByText('Choose an organization')).toBeNull()
    expect(save).not.toHaveBeenCalled()
    fireEvent.click(screen.getByRole('button', { name: en.settings.gateway.cloudUseSaved }))
    await waitFor(() => expect(selectConnection).toHaveBeenCalledWith(saved.id))
    expect(calls).toEqual(['logout', 'login', 'save'])
    expect(agentSignIn).toHaveBeenCalledWith(saved.url)
    expect(save).toHaveBeenCalledWith({ ...saved, org: 'new-team' })
    expect(saveConnectionConfig).not.toHaveBeenCalled()
    registry.value = null
  })
  it('keeps saved Cloud instances usable without discovery and marks the live source, not the default', async () => {
    getConnectionConfig.mockResolvedValue({ ...localConnection, mode: 'cloud', remoteUrl: 'https://a.example' })
    registry.value = {
      connections: [
        { id: 'saved-a', kind: 'cloud', label: 'Research', url: 'https://a.example', authMode: 'oauth' },
        { id: 'saved-b', kind: 'cloud', label: 'Writing', url: 'https://b.example', authMode: 'oauth' }
      ]
    }
    const agentSignIn = vi.fn()
    const applyConnectionConfig = vi.fn()
    Object.assign(window.hermesDesktop, {
      applyConnectionConfig,
      cloud: {
        status: vi.fn().mockResolvedValue({ signedIn: false }),
        agentSignIn
      }
    })
    render(<GatewaySettings embedded />)
    const research = await screen.findByText('Research')
    const row = research.closest('[data-slot]') ?? research.parentElement!.parentElement!
    fireEvent.click(within(row as HTMLElement).getByRole('button', { name: en.settings.gateway.cloudUseSaved }))
    await waitFor(() => expect(selectConnection).toHaveBeenCalledWith('saved-a'))
    expect(screen.getByText('Active in this window')).toBeTruthy()
    expect(agentSignIn).not.toHaveBeenCalled()
    expect(applyConnectionConfig).not.toHaveBeenCalled()
    registry.value = null
  })
  it('edits the primary connection while this window is on another one', async () => {
    getConnectionConfig.mockResolvedValue({
      ...localConnection,
      mode: 'remote',
      remoteUrl: 'http://studio:9119'
    })
    registry.value = {
      primary: 'studio',
      connections: [
        { id: 'studio', kind: 'remote', label: 'Studio', url: 'http://studio:9119', authMode: 'token' },
        { id: 'homelab', kind: 'remote', label: 'Homelab', url: 'http://homelab:9119', authMode: 'token' }
      ]
    }
    activeId.value = 'homelab'

    try {
      render(<GatewaySettings embedded />)

      expect(await screen.findByDisplayValue('http://studio:9119')).toBeTruthy()
      expect(screen.queryByDisplayValue('http://homelab:9119')).toBeNull()
    } finally {
      registry.value = null
      activeId.value = 'saved-b'
    }
  })
  it('authenticates and saves only the chosen discovered instance with its friendly name', async () => {
    registry.value = null
    getConnectionConfig.mockResolvedValue({ ...localConnection, mode: 'cloud' })
    const agentSignIn = vi.fn().mockResolvedValue({ connected: true })
    const applyConnectionConfig = vi.fn().mockResolvedValue({ ...localConnection, mode: 'cloud' })
    Object.assign(window.hermesDesktop, {
      applyConnectionConfig,
      cloud: {
        status: vi.fn().mockResolvedValue({ signedIn: true }),
        agentSignIn,
        discover: vi.fn().mockResolvedValue({
          agents: [
            { id: 'new-a', name: 'Research Bot', dashboardUrl: 'https://new-a.example' },
            { id: 'new-b', name: 'Writing Bot', dashboardUrl: 'https://new-b.example' }
          ],
          org: { id: 'org-a' }
        })
      }
    })
    render(<GatewaySettings embedded />)
    const buttons = await screen.findAllByRole('button', { name: /^Connect$/ })
    expect(agentSignIn).not.toHaveBeenCalled()
    expect(applyConnectionConfig).not.toHaveBeenCalled()
    fireEvent.click(buttons[0])
    await waitFor(() =>
      expect(applyConnectionConfig).toHaveBeenCalledWith({
        mode: 'cloud',
        remoteAuthMode: 'oauth',
        remoteUrl: 'https://new-a.example',
        cloudOrg: 'org-a',
        cloudName: 'Research Bot'
      })
    )
    // The discovered agent id rides along so main can exchange for it directly.
    expect(agentSignIn).toHaveBeenCalledExactlyOnceWith('https://new-a.example', 'new-a')
    expect(applyConnectionConfig).toHaveBeenCalledTimes(1)
  })
  it('"Change org" re-runs the browser sign-in (the session is pinned to one org) and re-discovers', async () => {
    registry.value = null
    getConnectionConfig.mockResolvedValue({ ...localConnection, mode: 'cloud' })
    const login = vi.fn().mockResolvedValue({ ok: true, signedIn: true })
    const logout = vi.fn()

    const discover = vi.fn().mockResolvedValue({
      agents: [{ id: 'a1', name: 'Team A agent', dashboardUrl: 'https://a1.example' }],
      org: { id: 'org-a' }
    })

    Object.assign(window.hermesDesktop, {
      cloud: { status: vi.fn().mockResolvedValue({ signedIn: true }), login, logout, discover, agentSignIn: vi.fn() }
    })
    render(<GatewaySettings embedded />)
    await screen.findByText('Team A agent')
    discover.mockResolvedValue({
      agents: [{ id: 'b1', name: 'Team B agent', dashboardUrl: 'https://b1.example' }],
      org: { id: 'org-b' }
    })
    fireEvent.click(screen.getByRole('button', { name: 'Change org' }))
    await screen.findByText('Team B agent')
    expect(login).toHaveBeenCalledTimes(1)
    // The old session is replaced by the new sign-in, never torn down first.
    expect(logout).not.toHaveBeenCalled()
    // Discovery never sends a team: the bearer pins it.
    expect(discover.mock.lastCall?.[0]).toBeUndefined()
  })
  it('"Change org" keeps the current org and agents while the browser is open, and can be cancelled', async () => {
    registry.value = null
    getConnectionConfig.mockResolvedValue({ ...localConnection, mode: 'cloud' })
    let finishLogin!: (value: any) => void
    const login = vi.fn(() => new Promise(resolve => (finishLogin = resolve)))

    const cancelLogin = vi.fn(async () => {
      finishLogin({ ok: false, signedIn: true, cancelled: true })

      return { cancelled: true }
    })

    const discover = vi.fn().mockResolvedValue({
      agents: [{ id: 'a1', name: 'Team A agent', dashboardUrl: 'https://a1.example' }],
      org: { id: 'org-a' }
    })

    Object.assign(window.hermesDesktop, {
      cloud: {
        status: vi.fn().mockResolvedValue({ signedIn: true }),
        login,
        cancelLogin,
        loginUrl: vi.fn().mockResolvedValue({ url: null }),
        logout: vi.fn(),
        discover,
        agentSignIn: vi.fn()
      }
    })
    render(<GatewaySettings embedded />)
    await screen.findByText('Team A agent')
    fireEvent.click(screen.getByRole('button', { name: 'Change org' }))

    // The browser flow is pending: nothing is torn down meanwhile.
    const cancel = await screen.findByRole('button', { name: 'Cancel sign-in' })
    expect(screen.getByText('Team A agent')).toBeTruthy()
    expect(screen.getByRole('button', { name: 'Change org' })).toBeTruthy()

    fireEvent.click(cancel)
    await waitFor(() => expect(cancelLogin).toHaveBeenCalledTimes(1))
    await waitFor(() => expect(screen.queryByRole('button', { name: 'Cancel sign-in' })).toBeNull())
    // Discovery re-runs after the flow ends, and the list stays populated.
    await waitFor(() => expect(discover).toHaveBeenCalledTimes(2))
    expect(screen.getByText('Team A agent')).toBeTruthy()
    expect(notifyErrorMock).not.toHaveBeenCalled()
  })
  it('a failed or timed-out "Change org" sign-in leaves the agent list usable', async () => {
    registry.value = null
    getConnectionConfig.mockResolvedValue({ ...localConnection, mode: 'cloud' })
    const login = vi.fn().mockRejectedValue(new Error('Native sign-in timed out.'))

    const discover = vi.fn().mockResolvedValue({
      agents: [{ id: 'a1', name: 'Team A agent', dashboardUrl: 'https://a1.example' }],
      org: { id: 'org-a' }
    })

    Object.assign(window.hermesDesktop, {
      cloud: { status: vi.fn().mockResolvedValue({ signedIn: true }), login, discover, agentSignIn: vi.fn() }
    })
    render(<GatewaySettings embedded />)
    await screen.findByText('Team A agent')
    fireEvent.click(screen.getByRole('button', { name: 'Change org' }))
    await waitFor(() => expect(notifyErrorMock).toHaveBeenCalledTimes(1))
    await waitFor(() => expect(discover).toHaveBeenCalledTimes(2))
    expect(screen.getByText('Team A agent')).toBeTruthy()
    expect(screen.queryByRole('button', { name: 'Cancel sign-in' })).toBeNull()
  })
  it('T3/U1/U2: during "Change org" the org switch is disabled, Sign out stays idle, and focus moves to Cancel', async () => {
    registry.value = null
    getConnectionConfig.mockResolvedValue({ ...localConnection, mode: 'cloud' })

    Object.assign(window.hermesDesktop, {
      cloud: {
        status: vi.fn().mockResolvedValue({ signedIn: true }),
        login: vi.fn(() => new Promise(() => undefined)),
        cancelLogin: vi.fn(),
        loginUrl: vi.fn().mockResolvedValue({ url: null }),
        logout: vi.fn(),
        discover: vi.fn().mockResolvedValue({
          agents: [{ id: 'a1', name: 'Team A agent', dashboardUrl: 'https://a1.example' }],
          org: { id: 'org-a' }
        }),
        agentSignIn: vi.fn()
      }
    })
    render(<GatewaySettings embedded />)
    await screen.findByText('Team A agent')
    fireEvent.click(screen.getByRole('button', { name: 'Change org' }))

    const cancel = await screen.findByRole('button', { name: 'Cancel sign-in' })
    // T3: a second "Change org" cannot start while the browser flow is open.
    expect((screen.getByRole('button', { name: 'Change org' }) as HTMLButtonElement).disabled).toBe(true)
    // U1: this is not a sign-out; the Sign out control is not busy or disabled.
    expect((screen.getByRole('button', { name: 'Sign out' }) as HTMLButtonElement).disabled).toBe(false)
    // U2: the pending row is announced, the link is not copyable yet, and
    // keyboard focus lands on the way out.
    const status = screen.getByRole('status')
    expect(status.getAttribute('aria-live')).toBe('polite')
    expect((within(status).getByRole('button', { name: 'Copy sign-in link' }) as HTMLButtonElement).disabled).toBe(true)
    await waitFor(() => expect(globalThis.document.activeElement).toBe(cancel))
  })
  it('U1: signing out during a pending "Change org" cancels that browser flow and clears the pending row', async () => {
    registry.value = null
    getConnectionConfig.mockResolvedValue({ ...localConnection, mode: 'cloud' })
    const cancelLogin = vi.fn().mockResolvedValue({ cancelled: true })

    Object.assign(window.hermesDesktop, {
      cloud: {
        status: vi.fn().mockResolvedValue({ signedIn: true }),
        login: vi.fn(() => new Promise(() => undefined)),
        cancelLogin,
        loginUrl: vi.fn().mockResolvedValue({ url: null }),
        logout: vi.fn().mockResolvedValue({ ok: true, signedIn: false }),
        discover: vi.fn().mockResolvedValue({
          agents: [{ id: 'a1', name: 'Team A agent', dashboardUrl: 'https://a1.example' }],
          org: { id: 'org-a' }
        }),
        agentSignIn: vi.fn()
      }
    })
    render(<GatewaySettings embedded />)
    await screen.findByText('Team A agent')
    fireEvent.click(screen.getByRole('button', { name: 'Change org' }))
    await screen.findByRole('button', { name: 'Cancel sign-in' })
    fireEvent.click(screen.getByRole('button', { name: 'Sign out' }))
    await waitFor(() => expect(cancelLogin).toHaveBeenCalledTimes(1))
    expect(await screen.findByRole('button', { name: 'Sign in to Hermes Cloud' })).toBeTruthy()
    expect(screen.queryByRole('button', { name: 'Cancel sign-in' })).toBeNull()
  })
  it('6: a needsCloudLogin rejection that crossed IPC (plain Error, wrapped message) flips the panel to signed out', async () => {
    registry.value = null
    getConnectionConfig.mockResolvedValue({ ...localConnection, mode: 'cloud' })

    const ipcError = new Error(
      "Error invoking remote method 'hermes:cloud:discover': Error: Your Hermes Cloud session has expired. Open Settings → Gateway and sign in again."
    )

    Object.assign(window.hermesDesktop, {
      cloud: {
        status: vi.fn().mockResolvedValue({ signedIn: true }),
        discover: vi.fn().mockRejectedValue(ipcError),
        agentSignIn: vi.fn()
      }
    })
    render(<GatewaySettings embedded />)
    expect(await screen.findByRole('button', { name: 'Sign in to Hermes Cloud' })).toBeTruthy()
    expect(screen.queryByRole('button', { name: 'Sign out' })).toBeNull()
  })
  it('offers to copy the pending sign-in link when the browser did not open', async () => {
    registry.value = null
    getConnectionConfig.mockResolvedValue({ ...localConnection, mode: 'cloud' })
    const writeText = vi.fn().mockResolvedValue(undefined)
    Object.defineProperty(navigator, 'clipboard', { configurable: true, value: { writeText } })
    const url = 'https://portal.example/oauth/authorize?client_id=hermes-desktop'

    Object.assign(window.hermesDesktop, {
      cloud: {
        status: vi.fn().mockResolvedValue({ signedIn: false }),
        login: vi.fn(() => new Promise(() => undefined)),
        cancelLogin: vi.fn(),
        loginUrl: vi.fn().mockResolvedValue({ url }),
        discover: vi.fn(),
        agentSignIn: vi.fn()
      }
    })
    render(<GatewaySettings embedded />)
    fireEvent.click(await screen.findByRole('button', { name: 'Sign in to Hermes Cloud' }))
    const copyLink = await screen.findByRole('button', { name: 'Copy sign-in link' })
    // Enabled once main reports the authorize URL.
    await waitFor(() => expect((copyLink as HTMLButtonElement).disabled).toBe(false))
    fireEvent.click(copyLink)
    await waitFor(() => expect(writeText).toHaveBeenCalledWith(url))
  })
  // #114856: an env-pinned remote (HERMES_DESKTOP_REMOTE_URL) whose session
  // lapsed could not be re-authenticated from Settings → Gateway at all — the
  // whole remote block (URL + probe + Authentication) was hidden behind
  // `!state.envOverride`, so the recovery card's "Gateway settings" escape led
  // to a read-only banner with no sign-in, leaving "Use local gateway" as the
  // only way back in. The env override pins the URL, not the browser session
  // (docs: "you still sign in from the Gateway settings panel"), so the
  // Authentication row must stay reachable — its controls are not env-owned.
  describe('env-override remote', () => {
    const envUrl = 'http://100.116.104.53:9191'

    const envRemote = {
      ...localConnection,
      envOverride: true,
      mode: 'remote',
      remoteAuthMode: 'token',
      remoteUrl: envUrl
    }

    const oauthProbe = {
      authMode: 'oauth',
      providers: [{ displayName: 'Nous Research', name: 'nous', supportsPassword: false }],
      reachable: true
    }

    it('reaches sign-in for a lapsed session instead of a dead env banner', async () => {
      const oauthLoginConnectionConfig = vi.fn().mockResolvedValue({ connected: true })
      const probeConnectionConfig = vi.fn().mockResolvedValue(oauthProbe)

      getConnectionConfig.mockResolvedValue({ ...envRemote, remoteOauthConnected: false })
      // Sign-in persists the URL + oauth mode before opening the login window;
      // the saved echo must stay remote or the signing sequence resets.
      saveConnectionConfig.mockResolvedValue({ ...envRemote, remoteAuthMode: 'oauth' })
      Object.assign(window.hermesDesktop, { oauthLoginConnectionConfig, probeConnectionConfig })

      render(<GatewaySettings embedded />)

      // The env override still owns the URL: the editor stays read-only.
      expect(((await screen.findByDisplayValue(envUrl)) as HTMLInputElement).disabled).toBe(true)

      fireEvent.click(await screen.findByRole('button', { name: 'Sign in with Nous Research' }))

      await waitFor(() => expect(oauthLoginConnectionConfig).toHaveBeenCalledWith(envUrl))
    })

    it('a Deny in the browser is a quiet "not signed in", not a warning', async () => {
      const oauthLoginConnectionConfig = vi.fn().mockResolvedValue({ ok: false, connected: false, cancelled: true })

      getConnectionConfig.mockResolvedValue({ ...envRemote, remoteOauthConnected: false })
      saveConnectionConfig.mockResolvedValue({ ...envRemote, remoteAuthMode: 'oauth' })
      Object.assign(window.hermesDesktop, {
        oauthLoginConnectionConfig,
        probeConnectionConfig: vi.fn().mockResolvedValue(oauthProbe)
      })

      render(<GatewaySettings embedded />)
      fireEvent.click(await screen.findByRole('button', { name: 'Sign in with Nous Research' }))
      await waitFor(() => expect(oauthLoginConnectionConfig).toHaveBeenCalledWith(envUrl))
      await new Promise(r => setTimeout(r, 10))
      expect(notifyMock).not.toHaveBeenCalledWith(expect.objectContaining({ kind: 'warning' }))
      expect(notifyErrorMock).not.toHaveBeenCalled()
    })

    it('leaves a saved (non-env) remote session editable and unchanged', async () => {
      const oauthLoginConnectionConfig = vi.fn()

      getConnectionConfig.mockResolvedValue({ ...envRemote, envOverride: false, remoteOauthConnected: false })
      Object.assign(window.hermesDesktop, {
        oauthLoginConnectionConfig,
        probeConnectionConfig: vi.fn().mockResolvedValue(oauthProbe)
      })

      render(<GatewaySettings embedded />)

      expect(((await screen.findByDisplayValue(envUrl)) as HTMLInputElement).disabled).toBe(false)
      expect(await screen.findByRole('button', { name: 'Sign in with Nous Research' })).toBeTruthy()
      expect(oauthLoginConnectionConfig).not.toHaveBeenCalled()
    })
  })

  // The Webapp is served by one Hermes host and can only reach that host, so no
  // mode switch, Cloud sign-in or saved connection can act there. What applies
  // is which host this is and, behind the sign-in gate, signing out of it.
  describe('in the Webapp', () => {
    // A gated host signs its browser in with a cookie; an unauthenticated one through its private launch link.
    const installWebapp = (credential: 'gated' | 'launch-link') => {
      Reflect.deleteProperty(window, 'hermesDesktop')

      if (credential === 'gated') {
        Object.assign(window, { __HERMES_AUTH_REQUIRED__: true })
      } else {
        seedWebappSession('served-token')
      }

      const fetchMock = vi.fn().mockResolvedValue(new Response('', { status: 200 }))
      vi.stubGlobal('fetch', fetchMock)
      expect(installBrowserDesktopBridge()).toBe(true)

      return fetchMock
    }

    afterEach(() => {
      Reflect.deleteProperty(window, '__HERMES_AUTH_REQUIRED__')
      clearWebappSession()
    })

    it.each([false, true])('offers the serving host and its sign-out only (embedded: %s)', async embedded => {
      const fetchMock = installWebapp('gated')
      const toLogin = vi.fn((event: Event) => event.preventDefault())
      window.addEventListener('hermes:browser-reauth-required', toLogin, { once: true })

      render(<GatewaySettings embedded={embedded} />)

      const signOut = await screen.findByRole('button', { name: 'Sign out' })
      expect(screen.getByText(window.location.origin)).toBeTruthy()
      expect(screen.getAllByRole('button')).toEqual([signOut])
      expect(fetchMock).not.toHaveBeenCalled()

      fireEvent.click(signOut)

      await waitFor(() => expect(toLogin).toHaveBeenCalledTimes(1))
      const [requestUrl, init] = fetchMock.mock.calls[0] as [URL, RequestInit]
      expect(requestUrl.pathname).toBe('/auth/logout')
      expect(init.method).toBe('POST')
    })

    it('has nothing to sign out of on a launch-link host', async () => {
      installWebapp('launch-link')

      render(<GatewaySettings />)

      expect(await screen.findByText(window.location.origin)).toBeTruthy()
      expect(screen.queryAllByRole('button')).toEqual([])
    })
  })

  it('loads the machine-level connection config (no profile scoping)', async () => {
    render(<GatewaySettings />)
    expect(await screen.findByText(en.settings.gateway.localTitle)).toBeTruthy()

    // The page manages the machine's gateway connections; it must load the
    // global config, never a per-profile override.
    await waitFor(() => expect(getConnectionConfig).toHaveBeenCalledWith(null))
    expect(getConnectionConfig).not.toHaveBeenCalledWith(expect.any(String))

    // The legacy per-profile scope switcher must not render.
    expect(screen.queryByText('Applies to')).toBeNull()
    expect(screen.queryByText('All profiles')).toBeNull()
    expect(screen.queryByText('Use default gateway')).toBeNull()

    // Browser-host mode has no native secret store, so a bridge without that
    // capability must not advertise a keychain toggle that cannot work.
    expect(screen.queryByText('Encrypt saved secrets with the OS keychain')).toBeNull()
  }, 30_000)

  it('keeps native keychain encryption writable at its settings deep-link target', async () => {
    const setSecretStorageEncryption = vi.fn().mockResolvedValue({ on: true })
    Object.assign(window.hermesDesktop, {
      getSecretStorageEncryption: vi.fn().mockResolvedValue({ on: false }),
      setSecretStorageEncryption
    })

    render(<GatewaySettings />)
    const toggle = await screen.findByRole('switch', { name: 'Encrypt saved secrets with the OS keychain' })
    const target = window.document.getElementById(settingElementId(SETTING_IDS.gateway.keychainEncryption))
    expect(target?.contains(toggle)).toBe(true)
    fireEvent.click(toggle)
    await waitFor(() => expect(setSecretStorageEncryption).toHaveBeenCalledExactlyOnceWith(true))
    expect(toggle.getAttribute('aria-checked')).toBe('true')
  })

  // A saved cloud connection on a local-primary device has exactly one
  // recovery when its gateway session lapses: the silent portal cascade. The
  // dial's error copy sends the user to Settings → Gateways, so the "Use
  // gateway" action there must run that cascade and retry the switch — a
  // plain reauth failure toast would point at a page that cannot help.
  describe('saved cloud gateway re-auth', () => {
    const reauthError = new GatewayReauthRequiredError(
      'Reached the gateway over HTTP, but the OAuth session was rejected while minting a WebSocket ticket.'
    )

    const saved = {
      id: 'saved-a',
      kind: 'cloud',
      label: 'Research',
      url: 'https://a.example',
      authMode: 'oauth'
    }

    const mountCloudPanelWith = (cloud: Record<string, unknown>) => {
      getConnectionConfig.mockResolvedValue({ ...localConnection, mode: 'cloud', remoteUrl: saved.url })
      registry.value = { connections: [saved] }
      Object.assign(window.hermesDesktop, { cloud })
    }

    it('re-signs a lapsed saved gateway session via the portal cascade and retries the switch', async () => {
      mountCloudPanelWith({
        status: vi.fn().mockResolvedValue({ signedIn: true }),
        login: vi.fn(),
        agentSignIn: vi.fn().mockResolvedValue({ connected: true })
      })
      const oauthLogoutConnectionConfig = vi.fn().mockResolvedValue({ ok: true })
      Object.assign(window.hermesDesktop, { oauthLogoutConnectionConfig })
      selectConnection.mockRejectedValueOnce(reauthError).mockResolvedValueOnce(undefined)

      render(<GatewaySettings embedded />)
      const row = (await screen.findByText('Research')).closest('[data-slot]') as HTMLElement
      fireEvent.click(within(row).getByRole('button', { name: en.settings.gateway.cloudUseSaved }))

      await waitFor(() => expect(selectConnection).toHaveBeenCalledTimes(2))
      expect(selectConnection).toHaveBeenNthCalledWith(1, saved.id)
      expect(selectConnection).toHaveBeenNthCalledWith(2, saved.id)
      expect(oauthLogoutConnectionConfig).toHaveBeenCalledWith(saved.url)
      expect(window.hermesDesktop!.cloud!.agentSignIn).toHaveBeenCalledWith(saved.url)
      // The portal session was already live: no interactive portal login.
      expect(window.hermesDesktop!.cloud!.login).not.toHaveBeenCalled()
      registry.value = null
    })

    it('fails closed instead of cascading against an empty saved dashboard URL', async () => {
      const savedWithoutUrl = {
        id: 'saved-without-url',
        kind: 'cloud',
        label: 'Incomplete',
        authMode: 'oauth'
      }

      getConnectionConfig.mockResolvedValue({ ...localConnection, mode: 'cloud', remoteUrl: '' })
      registry.value = { connections: [savedWithoutUrl] }
      const agentSignIn = vi.fn()
      const oauthLogoutConnectionConfig = vi.fn()
      Object.assign(window.hermesDesktop, {
        oauthLogoutConnectionConfig,
        cloud: {
          status: vi.fn().mockResolvedValue({ signedIn: true }),
          login: vi.fn(),
          agentSignIn
        }
      })
      selectConnection.mockRejectedValueOnce(reauthError)

      render(<GatewaySettings embedded />)
      const row = (await screen.findByText('Incomplete')).closest('[data-slot]') as HTMLElement
      fireEvent.click(within(row).getByRole('button', { name: en.settings.gateway.cloudUseSaved }))

      await waitFor(() => expect(selectConnection).toHaveBeenCalledTimes(1))
      expect(oauthLogoutConnectionConfig).not.toHaveBeenCalled()
      expect(agentSignIn).not.toHaveBeenCalled()
      registry.value = null
    })

    it('does not cascade for a non-reauth switch failure', async () => {
      mountCloudPanelWith({
        status: vi.fn().mockResolvedValue({ signedIn: true }),
        login: vi.fn(),
        agentSignIn: vi.fn()
      })
      const oauthLogoutConnectionConfig = vi.fn()
      Object.assign(window.hermesDesktop, { oauthLogoutConnectionConfig })
      selectConnection.mockRejectedValueOnce(new Error('Timed out connecting to "Research".'))

      render(<GatewaySettings embedded />)
      const row = (await screen.findByText('Research')).closest('[data-slot]') as HTMLElement
      fireEvent.click(within(row).getByRole('button', { name: en.settings.gateway.cloudUseSaved }))

      await waitFor(() => expect(selectConnection).toHaveBeenCalledTimes(1))
      expect(oauthLogoutConnectionConfig).not.toHaveBeenCalled()
      expect(window.hermesDesktop!.cloud!.agentSignIn).not.toHaveBeenCalled()
      registry.value = null
    })

    it('signs into the portal first when that session has lapsed too', async () => {
      mountCloudPanelWith({
        status: vi.fn().mockResolvedValue({ signedIn: false }),
        login: vi.fn().mockResolvedValue({ ok: true, signedIn: true }),
        agentSignIn: vi.fn().mockResolvedValue({ connected: true })
      })
      const oauthLogoutConnectionConfig = vi.fn().mockResolvedValue({ ok: true })
      Object.assign(window.hermesDesktop, { oauthLogoutConnectionConfig })
      selectConnection.mockRejectedValueOnce(reauthError).mockResolvedValueOnce(undefined)

      render(<GatewaySettings embedded />)
      const row = (await screen.findByText('Research')).closest('[data-slot]') as HTMLElement
      fireEvent.click(within(row).getByRole('button', { name: en.settings.gateway.cloudUseSaved }))

      await waitFor(() => expect(selectConnection).toHaveBeenCalledTimes(2))
      expect(window.hermesDesktop!.cloud!.login).toHaveBeenCalledTimes(1)
      expect(window.hermesDesktop!.cloud!.agentSignIn).toHaveBeenCalledWith(saved.url)
      registry.value = null
    })
  })

  it('shows the remote cause for an unclassified SSH test failure, not the generic copy', async () => {
    getConnectionConfig.mockResolvedValue({
      ...localConnection,
      mode: 'ssh',
      sshHost: 'build-box',
      sshUser: '',
      sshPort: 22,
      sshKeyPath: '',
      sshRemoteHermesPath: '',
      sshRemoteProfile: ''
    })
    const cause = 'The Windows remote probe failed. (probe: Path was not found: C:\\h\\bin\\python.exe)'
    const testConnectionConfig = vi.fn().mockResolvedValue({ reachable: false, sshError: 'unknown', error: cause })
    Object.assign(window.hermesDesktop, { testConnectionConfig })

    render(<GatewaySettings />)
    fireEvent.click(await screen.findByRole('button', { name: 'Test SSH' }))

    try {
      await waitFor(() =>
        expect($notifications.get()).toEqual(
          expect.arrayContaining([
            expect.objectContaining({ kind: 'error', message: expect.stringContaining('Path was not found') })
          ])
        )
      )
      expect($notifications.get().some((n: { message?: string }) => n.message === 'SSH connection failed.')).toBe(false)
    } finally {
      $notifications.set([])
    }
  })

  it('surfaces the Tailscale browser-check guidance for an interactive-auth SSH test failure', async () => {
    getConnectionConfig.mockResolvedValue({
      ...localConnection,
      mode: 'ssh',
      sshHost: 'build-box',
      sshUser: '',
      sshPort: 22,
      sshKeyPath: '',
      sshRemoteHermesPath: '',
      sshRemoteProfile: ''
    })
    const testConnectionConfig = vi.fn().mockResolvedValue({ reachable: false, sshError: 'interactive-auth' })
    Object.assign(window.hermesDesktop, { testConnectionConfig })

    render(<GatewaySettings />)
    fireEvent.click(await screen.findByRole('button', { name: 'Test SSH' }))

    // interactive-auth is the Tailscale browser-check class: the notification
    // must carry the "run ssh <host> true" guidance, not the generic
    // "SSH connection failed." fallback the table previously collapsed to.
    // (This file records notification calls, so read what was reported.)
    await waitFor(() =>
      expect(notifyErrorMock).toHaveBeenCalledWith(
        expect.objectContaining({ message: expect.stringContaining('ssh <host> true') }),
        expect.anything()
      )
    )
    expect(notifyErrorMock.mock.calls.some(([error]) => (error as Error)?.message === 'SSH connection failed.')).toBe(
      false
    )
  })

  it('opens a focused, typeable custom SSH host input on the first "Custom" selection', async () => {
    getConnectionConfig.mockResolvedValue({
      ...localConnection,
      mode: 'ssh',
      sshHost: '',
      sshUser: '',
      sshPort: 22,
      sshKeyPath: '',
      sshRemoteHermesPath: '',
      sshRemoteProfile: ''
    })
    const sshConfigHosts = vi.fn().mockResolvedValue({ hosts: ['github.com'] })
    Object.assign(window.hermesDesktop, { sshConfigHosts })

    render(<GatewaySettings />)

    // With ~/.ssh/config aliases available the host field is a dropdown.
    fireEvent.click(await screen.findByRole('combobox'))
    fireEvent.click(screen.getByRole('option', { name: 'Custom (enter manually)…' }))

    // The FIRST pick swaps the dropdown for a free-text input, no round-trip
    // through another option needed.
    const hostRow = screen.getByText('Host').closest('.grid') as HTMLElement
    const input = within(hostRow).getByRole('textbox') as HTMLInputElement

    await waitFor(() => expect(document.activeElement).toBe(input))
    fireEvent.change(input, { target: { value: 'build-box' } })
    expect(input.value).toBe('build-box')

    // Clearing it and leaving the field backs out of Custom to the dropdown.
    fireEvent.change(input, { target: { value: '' } })
    fireEvent.blur(input)
    expect(await within(hostRow).findByRole('combobox')).toBeTruthy()
    expect(within(hostRow).queryByRole('textbox')).toBeNull()
  })

  it('hides an unknown cloud agent gateway status', async () => {
    cloudDiscover.mockResolvedValue({
      agents: [
        {
          dashboardGatewayState: 'unknown',
          dashboardUrl: 'https://agent.example.com',
          id: 'agent-1',
          name: 'Cloud Agent',
          status: 'active'
        }
      ],
      org: null
    })
    getConnectionConfig.mockResolvedValue({
      ...localConnection,
      mode: 'cloud',
      remoteUrl: 'https://portal.nousresearch.com'
    })

    render(<GatewaySettings />)

    expect(await screen.findByText('Cloud Agent')).toBeTruthy()
    expect(screen.queryByText('Status: unknown')).toBeNull()
  })

  it('hides an empty cloud agent gateway status', async () => {
    cloudDiscover.mockResolvedValue({
      agents: [
        {
          dashboardGatewayState: '',
          dashboardUrl: 'https://agent.example.com',
          id: 'agent-1',
          name: 'Cloud Agent',
          status: 'active'
        }
      ],
      org: null
    })
    getConnectionConfig.mockResolvedValue({
      ...localConnection,
      mode: 'cloud',
      remoteUrl: 'https://portal.nousresearch.com'
    })

    render(<GatewaySettings />)

    expect(await screen.findByText('Cloud Agent')).toBeTruthy()
    expect(screen.queryByText(/^Status:/)).toBeNull()
  })

  it('shows a known cloud agent gateway status', async () => {
    cloudDiscover.mockResolvedValue({
      agents: [
        {
          dashboardGatewayState: 'active',
          dashboardUrl: 'https://agent.example.com',
          id: 'agent-1',
          name: 'Cloud Agent',
          status: 'active'
        }
      ],
      org: null
    })
    getConnectionConfig.mockResolvedValue({
      ...localConnection,
      mode: 'cloud',
      remoteUrl: 'https://portal.nousresearch.com'
    })

    render(<GatewaySettings />)

    expect(await screen.findByText('Status: active')).toBeTruthy()
  })
})
