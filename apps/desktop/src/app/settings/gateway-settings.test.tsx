import { GatewayReauthRequiredError } from '@hermes/shared'
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeAll, beforeEach, describe, expect, it, onTestFinished, vi } from 'vitest'

import { I18nProvider } from '@/i18n'
import { de } from '@/i18n/de'
import { en } from '@/i18n/en'
import { installBrowserDesktopBridge } from '@/lib/browser-desktop-bridge'
import { $pendingConnectionId } from '@/store/connections'
import { _resetLocalAgentForTests, followLocalAgent } from '@/store/local-agent'
import { $notifications } from '@/store/notifications'
import { $newChatRoute } from '@/store/profile'
import { $connection } from '@/store/session'
import { noteUserSessionOpen } from '@/store/session-open-intent'
import { $shellChoice } from '@/store/shell-variant'
import { deferred } from '@/test/deferred'
import { fakeLocalAgent } from '@/test/fake-local-agent'
import { clearWebappSession, seedWebappSession } from '@/test/webapp-session'

// Collect the component graph before the behavioral test deadline starts.
import { cloudMachinesCopy } from './cloud-machines-copy'
import { GatewaySettings } from './gateway-settings'
import { SETTING_IDS, settingElementId } from './settings-manifest'

const cloudCopy = cloudMachinesCopy('en')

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

vi.mock('@nanostores/react', () => ({
  useStore: (store: any) => (typeof store.get === 'function' ? store.get() : store.value)
}))
vi.mock('@/store/connections', async () => ({
  $pendingConnectionId: (await import('nanostores')).atom<null | string>(null),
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
  it.each([
    [true, 'connection', 'saved-b', true],
    [true, 'connection', 'local', false],
    [false, 'connection', 'saved-b', true]
  ])('offers the added local agent (redesign=%s, page=%s, on=%s)', async (redesign, subpage, active, canOpen) => {
    $shellChoice.set(redesign)
    machineRegistry.render = redesign
    activeId.value = active
    $connection.set({ connectionId: active, mode: active === 'local' ? 'local' : 'remote' } as any)
    onTestFinished(() => {
      machineRegistry.render = false
      activeId.value = 'saved-b'
      _resetLocalAgentForTests()
      $connection.set(null)
      $newChatRoute.set(null)
    })
    const saved = {
      connections: [{ headerNames: [], id: 'local', kind: 'local', label: 'This device' }],
      launchMode: 'primary',
      primary: 'local',
      secureTokenStorage: true,
      version: 1
    }
    registry.value = saved
    Object.assign(window.hermesDesktop, {
      connections: { list: vi.fn().mockResolvedValue(saved), onChanged: vi.fn(() => () => {}) },
      localAgent: fakeLocalAgent({ status: 'ready' }).bridge,
      remoteOnlyBackend: true
    })
    followLocalAgent()
    await act(() => new Promise(resolve => setTimeout(resolve, 0)))

    render(<GatewaySettings subpage={subpage} />)
    const row = (await screen.findByText('This computer is ready')).closest('[data-slot="settings-row"]') as HTMLElement
    const open = within(row).queryByRole('button', { name: 'Open' })
    expect(Boolean(open)).toBe(canOpen)

    if (redesign) {
      const cloud = screen.getByRole('button', { name: new RegExp(en.settings.gateway.cloudTitle), pressed: false })
      fireEvent.click(cloud)
      expect(cloud.getAttribute('aria-pressed')).toBe('true')
    }

    if (open) {
      selectConnection.mockImplementation(async () => $connection.set({ connectionId: 'local', mode: 'local' } as any))
      fireEvent.click(open)
      await waitFor(() => expect($newChatRoute.get()).toEqual({ connectionId: 'local', profile: 'default' }))
    }
  })

  it.each([
    ['picked another machine', () => $pendingConnectionId.set('saved-c')],
    ['opened a chat', () => noteUserSessionOpen()],
    ['left Settings', () => void (window.location.hash = '#/artifacts')]
  ])('does not open the local agent when the user %s meanwhile', async (_name, meanwhile) => {
    $connection.set({ connectionId: 'saved-b', mode: 'remote' } as any)
    window.location.hash = '#/settings'
    onTestFinished(() => {
      _resetLocalAgentForTests()
      $connection.set(null)
      $newChatRoute.set(null)
      $pendingConnectionId.set(null)
      window.location.hash = ''
    })
    const saved = {
      connections: [{ headerNames: [], id: 'local', kind: 'local', label: 'This device' }],
      launchMode: 'primary',
      primary: 'local',
      secureTokenStorage: true,
      version: 1
    }
    registry.value = saved
    Object.assign(window.hermesDesktop, {
      connections: { list: vi.fn().mockResolvedValue(saved), onChanged: vi.fn(() => () => {}) },
      localAgent: fakeLocalAgent({ status: 'ready' }).bridge,
      remoteOnlyBackend: true
    })
    selectConnection.mockImplementation(async () => {
      $connection.set({ connectionId: 'local', mode: 'local' } as any)
      meanwhile()
    })
    followLocalAgent()
    await act(() => new Promise(resolve => setTimeout(resolve, 0)))

    render(<GatewaySettings subpage="connection" />)
    const row = (await screen.findByText('This computer is ready')).closest('[data-slot="settings-row"]') as HTMLElement
    fireEvent.click(within(row).getByRole('button', { name: 'Open' }))
    await waitFor(() => expect(selectConnection).toHaveBeenCalledOnce())
    await act(() => new Promise(resolve => setTimeout(resolve, 0)))
    expect($newChatRoute.get()).toBeNull()
  })

  it('offers to repair a local agent that could not be opened', async () => {
    $connection.set({ connectionId: 'saved-b', mode: 'remote' } as any)
    onTestFinished(() => {
      _resetLocalAgentForTests()
      $connection.set(null)
    })
    const saved = {
      connections: [{ headerNames: [], id: 'local', kind: 'local', label: 'This device' }],
      launchMode: 'primary',
      primary: 'local',
      secureTokenStorage: true,
      version: 1
    }
    const agent = fakeLocalAgent({ status: 'ready' })
    registry.value = saved
    Object.assign(window.hermesDesktop, {
      connections: { list: vi.fn().mockResolvedValue(saved), onChanged: vi.fn(() => () => {}) },
      localAgent: agent.bridge,
      remoteOnlyBackend: true
    })
    selectConnection.mockRejectedValue(new Error('no module named hermes_cli'))
    followLocalAgent()
    await act(() => new Promise(resolve => setTimeout(resolve, 0)))

    render(<GatewaySettings subpage="connection" />)
    const row = (await screen.findByText('This computer is ready')).closest('[data-slot="settings-row"]') as HTMLElement
    expect(within(row).queryByRole('button', { name: 'Repair' })).toBeNull()
    fireEvent.click(within(row).getByRole('button', { name: 'Open' }))
    fireEvent.click(await screen.findByRole('button', { name: 'Repair' }))
    await waitFor(() => expect(agent.calls('repair')).toBe(1))
  })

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

      expect(await screen.findByText('Saved gateway')).toBeTruthy()
      const overview = container.querySelector('.global-settings-overview')
      expect(overview).toBeTruthy()
      expect(within(overview as HTMLElement).getByText('Saved gateway')).toBeTruthy()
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

  it('does not offer the previous gateway token for a gateway saved with a sign-in', async () => {
    getConnectionConfig.mockResolvedValue({
      ...localConnection,
      mode: 'remote',
      remoteAuthMode: 'oauth',
      remoteTokenPreview: 'previous-gateway',
      remoteTokenSet: true,
      remoteUrl: 'https://b.example'
    })
    Object.assign(window.hermesDesktop, {
      probeConnectionConfig: vi
        .fn()
        .mockResolvedValue({ acceptsSessionToken: true, authMode: 'oauth', providers: [], reachable: true })
    })
    render(<GatewaySettings />)
    fireEvent.click(await screen.findByRole('button', { name: 'Use a session token instead' }))
    expect(screen.getByPlaceholderText('Paste session token')).toBeTruthy()
    expect((screen.getByRole('button', { name: 'Test remote' }) as HTMLButtonElement).disabled).toBe(true)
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
    fireEvent.click(within(row as HTMLElement).getByRole('button', { name: cloudCopy.page.useMachine }))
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

    it('keeps sign-in, with no token to choose, when the gateway takes both', async () => {
      getConnectionConfig.mockResolvedValue({ ...envRemote, remoteOauthConnected: false, remoteTokenSet: true })
      Object.assign(window.hermesDesktop, {
        probeConnectionConfig: vi.fn().mockResolvedValue({ ...oauthProbe, acceptsSessionToken: true })
      })
      render(<GatewaySettings embedded />)
      expect(await screen.findByRole('button', { name: 'Sign in with Nous Research' })).toBeTruthy()
      expect(screen.queryByRole('button', { name: 'Use a session token instead' })).toBeNull()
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
    const fetchedPaths = (fetchMock: { mock: { calls: unknown[][] } }) =>
      fetchMock.mock.calls.map(([url]) => (url as URL).pathname)

    // A gated host signs its browser in with a cookie; an unauthenticated one through its private launch link.
    const installWebapp = (credential: 'gated' | 'launch-link') => {
      Reflect.deleteProperty(window, 'hermesDesktop')

      if (credential === 'gated') {
        Object.assign(window, { __HERMES_AUTH_REQUIRED__: true })
      } else {
        seedWebappSession('served-token')
      }

      const fetchMock = vi.fn(async (url: URL) =>
        url.pathname === '/api/cloud/machines'
          ? Response.json({ accounts: [], portalBaseUrl: '', self: { machineId: null } })
          : new Response('', { status: 200 })
      )
      vi.stubGlobal('fetch', fetchMock)
      expect(installBrowserDesktopBridge()).toBe(true)

      return fetchMock
    }

    afterEach(() => {
      Reflect.deleteProperty(window, '__HERMES_AUTH_REQUIRED__')
      clearWebappSession()
    })

    it.each([false, true])(
      'renders the Connection mode cards and the Hermes Cloud view, with no URL form (embedded: %s)',
      async embedded => {
        const fetchMock = installWebapp('gated')
        const toLogin = vi.fn((event: Event) => event.preventDefault())
        window.addEventListener('hermes:browser-reauth-required', toLogin, { once: true })

        render(<GatewaySettings embedded={embedded} />)

        // Local is the machine serving the page, shown once (under the Local card it opens on).
        expect(await screen.findByRole('button', { name: 'Sign out' })).toBeTruthy()
        expect(screen.getAllByText(window.location.origin)).toHaveLength(1)
        fireEvent.click(screen.getByRole('button', { name: new RegExp(en.settings.gateway.cloudDesc) }))
        // The serving gateway holds the Nous sign-in: Cloud says how to sign in, never a URL and headers form.
        expect(await screen.findByText(cloudCopy.page.signInDesc)).toBeTruthy()
        expect(screen.queryByRole('textbox')).toBeNull()
        expect(fetchedPaths(fetchMock)).toContain('/api/cloud/machines')
        fireEvent.click(screen.getByRole('button', { name: new RegExp(en.settings.gateway.localDesc) }))
        const signOut = await screen.findByRole('button', { name: 'Sign out' })

        fireEvent.click(signOut)

        await waitFor(() => expect(toLogin).toHaveBeenCalledTimes(1))
        const logout = (fetchMock.mock.calls as unknown as [URL, RequestInit][]).find(
          ([url]) => url.pathname === '/auth/logout'
        )
        expect(logout?.[1].method).toBe('POST')
      }
    )

    it('adds a Remote connection by URL in place, like native Desktop', async () => {
      installWebapp('launch-link')
      machineRegistry.render = true
      onTestFinished(() => void (machineRegistry.render = false))

      render(<GatewaySettings />)

      expect(await screen.findByText(window.location.origin)).toBeTruthy()
      expect(screen.queryByRole('textbox')).toBeNull()
      fireEvent.click(screen.getByRole('button', { name: new RegExp(en.settings.gateway.remoteDesc) }))

      // The Remote card opens the saved-connection form for a URL right there, only for Remote.
      expect((await screen.findAllByRole('textbox')).length).toBeGreaterThan(0)
      expect(screen.queryByRole('button', { name: en.settings.connections.kindSsh })).toBeNull()
    })

    it('has nothing to sign out of on a launch-link host', async () => {
      installWebapp('launch-link')

      render(<GatewaySettings />)

      expect(await screen.findByText(window.location.origin)).toBeTruthy()
      expect(screen.queryByRole('button', { name: 'Sign out' })).toBeNull()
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
      fireEvent.click(within(row).getByRole('button', { name: cloudCopy.page.useMachine }))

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
      fireEvent.click(within(row).getByRole('button', { name: cloudCopy.page.useMachine }))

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
      fireEvent.click(within(row).getByRole('button', { name: cloudCopy.page.useMachine }))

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
      fireEvent.click(within(row).getByRole('button', { name: cloudCopy.page.useMachine }))

      await waitFor(() => expect(selectConnection).toHaveBeenCalledTimes(2))
      expect(window.hermesDesktop!.cloud!.login).toHaveBeenCalledTimes(1)
      expect(window.hermesDesktop!.cloud!.agentSignIn).toHaveBeenCalledWith(saved.url)
      registry.value = null
    })

    it('disconnects an active saved Cloud machine, switches back to local, and never calls cloud.logout', async () => {
      const cloudLogout = vi.fn()
      const remove = vi.fn().mockResolvedValue({
        ok: true,
        registry: {
          connections: [{ id: 'local', kind: 'local', label: 'This device', tokenPreview: null, tokenSet: false }],
          primary: 'local',
          secureTokenStorage: true,
          version: 2
        }
      })

      getConnectionConfig.mockResolvedValue({ ...localConnection, mode: 'cloud', remoteUrl: saved.url })
      activeId.value = saved.id
      registry.value = {
        connections: [{ id: 'local', kind: 'local', label: 'This device' }, saved]
      }
      Object.assign(window.hermesDesktop, {
        cloud: {
          logout: cloudLogout,
          status: vi.fn().mockResolvedValue({ signedIn: true })
        },
        connections: {
          list: vi.fn().mockResolvedValue(registry.value),
          remove
        }
      })

      try {
        render(<GatewaySettings embedded />)
        const row = (await screen.findByText('Research')).closest('[data-slot]') as HTMLElement
        expect(within(row).getByText(cloudCopy.page.active)).toBeTruthy()
        fireEvent.click(within(row).getByRole('button', { name: 'Disconnect' }))

        const dialog = await screen.findByRole('dialog')
        fireEvent.click(within(dialog).getByRole('button', { name: 'Disconnect' }))

        await waitFor(() => expect(remove).toHaveBeenCalledExactlyOnceWith(saved.id))
        await waitFor(() => expect(selectConnection).toHaveBeenCalledWith('local', { preserveRoute: true }))
        expect(cloudLogout).not.toHaveBeenCalled()
      } finally {
        registry.value = null
        activeId.value = 'saved-b'
      }
    })
  })

  it('clears the previous host’s hidden profile pin and port when saving another SSH host', async () => {
    getConnectionConfig.mockResolvedValue({
      ...localConnection,
      mode: 'ssh',
      sshHost: 'first-box',
      sshPort: 2222,
      sshRemoteProfile: 'research'
    })

    render(<GatewaySettings />)
    fireEvent.change(await screen.findByDisplayValue('first-box'), { target: { value: 'second-box' } })
    fireEvent.click(screen.getByRole('button', { name: 'Save for next restart' }))

    await waitFor(() =>
      expect(saveConnectionConfig).toHaveBeenCalledWith(
        expect.objectContaining({ mode: 'ssh', sshHost: 'second-box', sshPort: null, sshRemoteProfile: '' })
      )
    )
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
      expect(notifyMock).toHaveBeenCalledWith(
        expect.objectContaining({ kind: 'error', message: expect.stringContaining('ssh <host> true') })
      )
    )
    expect(notifyErrorMock).not.toHaveBeenCalled()
  })

  it('shows a classified SSH reason that is longer in another language', async () => {
    getConnectionConfig.mockResolvedValue({ ...localConnection, mode: 'ssh', sshHost: 'build-box', sshPort: 22 })
    const testConnectionConfig = vi.fn().mockResolvedValue({ reachable: false, sshError: 'interactive-auth' })
    Object.assign(window.hermesDesktop, { testConnectionConfig })
    const copy = de.settings.gateway

    render(
      <I18nProvider configClient={null} initialLocale="de">
        <GatewaySettings />
      </I18nProvider>
    )
    fireEvent.click(await screen.findByRole('button', { name: copy.sshTestConnection }))

    await waitFor(() =>
      expect($notifications.get().map((n: { message?: string }) => n.message)).toContain(copy.sshErrInteractiveAuth)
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

  it('keeps the Classic startup toggle visible on a local connection even with envOverride (parity with Settings search)', async () => {
    const prevConnection = $connection.get()
    onTestFinished(() => $connection.set(prevConnection))
    $shellChoice.set(false)
    $connection.set({ mode: 'local', url: 'http://127.0.0.1:8642' } as any)
    getConnectionConfig.mockResolvedValue({ ...localConnection, envOverride: true })
    Object.assign(window.hermesDesktop, {
      gatewayService: {
        get: vi.fn().mockResolvedValue({
          available: true,
          backend: 'systemd',
          choice: 'install',
          enabled: true,
          installed: true,
          managed: false,
          reason: null
        }),
        onChanged: vi.fn(() => () => {}),
        set: vi.fn()
      }
    })

    render(<GatewaySettings />)

    expect(await screen.findByRole('switch', { name: en.gatewayAutostart.title })).toBeTruthy()
  })
})
