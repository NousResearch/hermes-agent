// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { DesktopBootstrapEvent, DesktopBootstrapState } from '@/global'

import { DesktopInstallOverlay } from './desktop-install-overlay'

function bootstrapState(overrides: Partial<DesktopBootstrapState> = {}): DesktopBootstrapState {
  return {
    active: false,
    manifest: null,
    stages: {},
    error: null,
    log: [],
    startedAt: null,
    completedAt: null,
    setupChoice: null,
    unsupportedPlatform: null,
    bundled: false,
    ...overrides
  }
}

function installDesktopMock(state: DesktopBootstrapState) {
  const bootstrapListeners = new Set<(event: DesktopBootstrapEvent) => void>()

  const desktop = {
    getBootstrapState: vi.fn().mockResolvedValue(state),
    onBootstrapEvent: vi.fn((listener: (event: DesktopBootstrapEvent) => void) => {
      bootstrapListeners.add(listener)

      return () => bootstrapListeners.delete(listener)
    }),
    continueBootstrapLocal: vi.fn().mockResolvedValue({ ok: true }),
    resetBootstrap: vi.fn().mockResolvedValue({ ok: true }),
    probeConnectionConfig: vi.fn(),
    testConnectionConfig: vi.fn(),
    applyConnectionConfig: vi.fn(),
    oauthLoginConnectionConfig: vi.fn(),
    openExternal: vi.fn(),
    emitBootstrapEvent: (event: DesktopBootstrapEvent) => {
      for (const listener of bootstrapListeners) {
        listener(event)
      }
    }
  }

  Object.defineProperty(window, 'hermesDesktop', {
    configurable: true,
    value: desktop
  })

  return desktop
}

// Resolve the instant a node commits, via MutationObserver rather than
// waitFor's polling timer. findBy* only settles on a timer tick, by which
// point React has already drained its passive effects — that hides any bug
// living in the window between paint and effect.
function whenPresent(text: string): Promise<HTMLElement> {
  return new Promise(resolve => {
    const existing = screen.queryByText(text)

    if (existing) {
      resolve(existing)

      return
    }

    const observer = new MutationObserver(() => {
      const node = screen.queryByText(text)

      if (node) {
        observer.disconnect()
        resolve(node)
      }
    })

    observer.observe(document.body, { childList: true, subtree: true, characterData: true })
  })
}

beforeEach(() => {
  vi.restoreAllMocks()
})

afterEach(() => {
  cleanup()
  vi.useRealTimers()
  Reflect.deleteProperty(window, 'hermesDesktop')
})

describe('DesktopInstallOverlay first-run setup', () => {
  it('says so on the button when the install command could not be copied', async () => {
    const desktop = installDesktopMock(
      bootstrapState({
        unsupportedPlatform: {
          platform: 'linux',
          activeRoot: '/lab/unused',
          installCommand: 'curl example | bash',
          docsUrl: 'https://example.com'
        }
      })
    )

    Object.assign(desktop, { writeClipboard: vi.fn().mockRejectedValue(new Error('Write permission denied')) })
    render(<DesktopInstallOverlay />)

    fireEvent.click(await screen.findByRole('button', { name: 'Copy command' }))

    expect(await screen.findByRole('button', { name: 'Copy failed' })).toBeTruthy()
  })

  it('offers the gateway flow on Light and links to a separate full download instead of bootstrapping', async () => {
    const desktop = installDesktopMock(bootstrapState({
      setupChoice: { platform: 'linux', activeRoot: '/lab/unused', local: 'none', bundled: false }
    }))
    Object.assign(desktop, { remoteOnlyBackend: true })
    render(<DesktopInstallOverlay />)

    expect(await screen.findByRole('button', { name: 'Sign in with Nous Portal' })).toBeTruthy()
    expect(screen.getByRole('button', { name: 'Run Hermes on this computer' })).toBeTruthy()
    fireEvent.click(screen.getByRole('button', { name: 'Connect to a self-hosted agent' }))
    expect(screen.getByLabelText('Hermes gateway URL')).toBeTruthy()
    expect(screen.getByRole('button', { name: 'Connect' }).hasAttribute('disabled')).toBe(true)
    fireEvent.click(screen.getByRole('button', { name: /back/i }))
    expect(screen.getByRole('button', { name: 'Connect to a self-hosted agent' })).toBeTruthy()
    expect(screen.queryByText(/install Hermes locally|Will install to|\/lab\/unused/i)).toBeNull()
    fireEvent.click(screen.getByRole('button', { name: 'Run Hermes on this computer' }))
    expect(desktop.openExternal).toHaveBeenCalledWith('https://hermesagent.com/desktop')
    expect(desktop.continueBootstrapLocal).not.toHaveBeenCalled()
  })

  function lightSetup() {
    const desktop = installDesktopMock(bootstrapState({
      setupChoice: { platform: 'linux', activeRoot: '/lab/unused', local: 'none', bundled: false }
    }))
    const cloud = {
      status: vi.fn().mockResolvedValue({ signedIn: false }),
      login: vi.fn().mockResolvedValue({ ok: true, signedIn: true }),
      loginUrl: vi.fn().mockResolvedValue({ url: 'https://portal.example.invalid/sign-in' }),
      logout: vi.fn().mockResolvedValue({ ok: true, signedIn: false }),
      discover: vi.fn().mockResolvedValue({ agents: [] }),
      agentSignIn: vi.fn().mockImplementation(async (baseUrl: string) => ({ connected: true, baseUrl })),
      cancelLogin: vi.fn().mockResolvedValue({ cancelled: true })
    }
    Object.assign(desktop, { remoteOnlyBackend: true, cloud })
    const { container } = render(<DesktopInstallOverlay />)

    return { cloud, container, desktop }
  }

  it('opens only the selected Portal agents, in selection order, without a local gateway', async () => {
    const { desktop, cloud } = lightSetup()
    const agent = (name: string) => ({ id: `id-${name}`, name, dashboardUrl: `https://${name}.example`, status: 'running', dashboardGatewayState: 'active' })
    cloud.discover.mockResolvedValue({
      agents: [agent('one'), agent('two'), agent('three'), { ...agent('four'), status: 'stopped' }, { ...agent('five'), dashboardUrl: null }],
      org: { id: 'org-1', name: 'Research' }
    })
    fireEvent.click(await screen.findByText('Sign in with Nous Portal'))
    expect(await screen.findByText('Research')).toBeTruthy()
    expect(cloud.login).toHaveBeenCalledOnce()
    expect(cloud.agentSignIn).not.toHaveBeenCalled()
    expect(screen.getByRole('checkbox', { name: /four/ }).hasAttribute('disabled')).toBe(true)
    expect(screen.getByRole('checkbox', { name: /five/ }).hasAttribute('disabled')).toBe(true)
    fireEvent.click(screen.getByRole('checkbox', { name: /three/ }))
    fireEvent.click(screen.getByRole('checkbox', { name: /one/ }))
    desktop.applyConnectionConfig.mockRejectedValueOnce(new Error('offline'))
    fireEvent.click(screen.getByRole('button', { name: 'Connect' }))
    expect(await screen.findByRole('alert')).toHaveProperty('textContent', 'Could not connect to that agent')
    expect(cloud.agentSignIn.mock.calls).toEqual([['https://three.example', 'id-three'], ['https://one.example', 'id-one']])
    expect(desktop.applyConnectionConfig).toHaveBeenCalledWith({
      mode: 'cloud', remoteUrl: 'https://three.example', remoteAuthMode: 'oauth', cloudOrg: 'org-1', cloudName: 'three',
      cloudSelection: [agent('three'), agent('one')]
    })
    fireEvent.click(screen.getByRole('button', { name: 'Connect' }))
    await waitFor(() => expect(desktop.applyConnectionConfig).toHaveBeenCalledTimes(2))
    expect(desktop.continueBootstrapLocal).not.toHaveBeenCalled()
  })

  it('identifies a failed Portal pick and offers recovery without printing provider errors', async () => {
    const { desktop, cloud } = lightSetup()
    const agents = ['first', 'second'].map(id => ({
      id, name: 'Research', dashboardUrl: `https://${id}.example`, status: 'running', dashboardGatewayState: 'active'
    }))
    cloud.discover.mockResolvedValue({ agents })
    fireEvent.click(await screen.findByText('Sign in with Nous Portal'))
    fireEvent.click(await screen.findByRole('checkbox', { name: /second/ }))
    fireEvent.click(screen.getByRole('checkbox', { name: /first/ }))
    cloud.agentSignIn.mockResolvedValueOnce({ connected: true, baseUrl: agents[1].dashboardUrl })
      .mockRejectedValueOnce(new Error('private provider detail'))
    fireEvent.click(screen.getByRole('button', { name: 'Connect' }))
    expect(await screen.findByRole('alert')).toHaveProperty(
      'textContent', 'Research · first: Could not connect to that agent. Refresh agent list'
    )
    expect(desktop.applyConnectionConfig).not.toHaveBeenCalled()

    desktop.applyConnectionConfig.mockResolvedValueOnce({ failedPick: 0 })
    fireEvent.click(screen.getByRole('button', { name: 'Connect' }))
    expect(await screen.findByRole('alert')).toHaveProperty(
      'textContent', 'Research · second: Could not connect to that agent. Refresh agent list'
    )
    fireEvent.click(screen.getByRole('button', { name: 'Refresh' }))
    expect(await screen.findByRole('checkbox', { name: /first/ })).toBeTruthy()
    expect(screen.queryByRole('alert')).toBeNull()
    expect(screen.getByRole('button', { name: 'Connect' }).hasAttribute('disabled')).toBe(true)
  })

  it('keeps selection order across searches and clears the filter when changing teams', async () => {
    const { desktop, cloud } = lightSetup()
    const agents = Array.from({ length: 11 }, (_, i) => ({
      id: `id-${i}`, name: `Agent ${i}`, dashboardUrl: `https://a${i}.example`, status: 'running', dashboardGatewayState: 'active'
    }))
    cloud.discover.mockResolvedValue({ agents, org: { name: 'Lab' } })
    fireEvent.click(await screen.findByText('Sign in with Nous Portal'))
    const search = await screen.findByRole('searchbox', { name: 'Search agents' })
    fireEvent.click(screen.getByRole('checkbox', { name: /Agent 8/ }))
    fireEvent.change(search, { target: { value: 'not in this team' } })
    expect(screen.getByText('No agents match your search.')).toBeTruthy()
    expect(screen.getByText('1 selected')).toBeTruthy()
    fireEvent.change(search, { target: { value: 'AGENT 2' } })
    expect(screen.getAllByRole('checkbox')).toHaveLength(1)
    fireEvent.click(screen.getByRole('checkbox', { name: /Agent 2/ }))
    expect(screen.getByText('2 selected')).toBeTruthy()
    desktop.applyConnectionConfig.mockRejectedValueOnce(new Error('offline'))
    fireEvent.click(screen.getByRole('button', { name: 'Connect' }))
    await screen.findByRole('alert')
    expect(desktop.applyConnectionConfig).toHaveBeenCalledWith(expect.objectContaining({ cloudSelection: [agents[8], agents[2]] }))
    fireEvent.keyDown(screen.getByRole('button', { name: 'Lab' }), { key: 'ArrowDown' })
    expect(screen.queryByText('Sign out')).toBeNull()
    cloud.discover.mockResolvedValue({ agents, org: { name: 'Field' } })
    fireEvent.click(await screen.findByRole('menuitem', { name: 'Sign in to another account' }))
    await screen.findByText('Field')
    expect(screen.getByRole('searchbox')).toHaveProperty('value', '')
    expect(screen.getByText('0 selected')).toBeTruthy()
    cloud.discover.mockResolvedValue({ agents: agents.slice(0, 10), org: { name: 'Field' } })
    fireEvent.click(screen.getByRole('button', { name: 'Refresh' }))
    await screen.findByText('Field')
    expect(screen.queryByRole('searchbox')).toBeNull()
    expect(screen.getAllByRole('checkbox')).toHaveLength(10)
    expect(cloud.logout).not.toHaveBeenCalled()
  })

  it('refreshes an empty team manually and waits for a choice even with one ready agent', async () => {
    const { cloud } = lightSetup()
    cloud.status.mockResolvedValue({ signedIn: true })
    fireEvent.click(await screen.findByText('Sign in with Nous Portal'))
    await screen.findByText('No cloud machines yet')
    fireEvent.focus(window)
    expect(cloud.discover).toHaveBeenCalledOnce()
    fireEvent.click(screen.getByText('Refresh agent list'))
    await screen.findByText('No cloud machines yet')
    expect(cloud.discover).toHaveBeenCalledTimes(2)
    cloud.discover.mockResolvedValue({
      agents: [{ id: 'a', name: 'Atlas', dashboardUrl: 'https://atlas.example', status: 'running', dashboardGatewayState: 'active' }]
    })
    fireEvent.click(screen.getByText('Refresh agent list'))
    await screen.findByRole('heading', { name: 'Choose your agents' })
    expect(screen.getByRole('checkbox', { name: /Atlas/ }).getAttribute('aria-checked')).toBe('false')
    expect(screen.getByRole('button', { name: 'Connect' }).hasAttribute('disabled')).toBe(true)
    expect(cloud.agentSignIn).not.toHaveBeenCalled()
  })

  it('keeps the team until Portal confirms a switch and never offers the current personal account again', async () => {
    const { cloud } = lightSetup()
    cloud.status.mockResolvedValue({ signedIn: true })
    cloud.discover.mockResolvedValueOnce({ agents: [], org: { id: 'org', name: 'Hermes CLI Org', isPersonal: false } })
    fireEvent.click(await screen.findByText('Sign in with Nous Portal'))
    const open = async () => {
      fireEvent.keyDown(await screen.findByRole('button', { name: 'Switch account' }), { key: 'Enter' })
      return screen.findByRole('menuitem', { name: 'Personal account' })
    }

    cloud.login.mockResolvedValueOnce({ ok: false, cancelled: true, signedIn: true })
    fireEvent.click(await open())
    await screen.findByText('Hermes CLI Org')
    expect(screen.queryByRole('menu')).toBeNull()
    expect(cloud.discover).toHaveBeenCalledOnce()

    const login = Promise.withResolvers<{ ok: boolean; signedIn: boolean }>()
    cloud.login.mockReturnValueOnce(login.promise)
    cloud.discover.mockResolvedValueOnce({ agents: [], org: { id: 'mine', name: 'Me', isPersonal: true } })
    fireEvent.click(await open())
    await screen.findByText('Choose your personal account in the browser.')
    await act(async () => login.resolve({ ok: true, signedIn: true }))
    await screen.findByText('Personal account')
    expect(screen.queryByText('Hermes CLI Org')).toBeNull()
    fireEvent.keyDown(screen.getByRole('button', { name: 'Switch account' }), { key: 'ArrowDown' })
    await screen.findByRole('menuitem', { name: 'Sign in to another account' })
    expect(screen.queryByRole('menuitem', { name: 'Personal account' })).toBeNull()
    expect(cloud.agentSignIn).not.toHaveBeenCalled()
    expect(cloud.logout).not.toHaveBeenCalled()
  })

  it('restores focus on Escape and ends the session only on explicit sign-out', async () => {
    const { cloud, container } = lightSetup()
    fireEvent.click(await screen.findByText('Sign in with Nous Portal'))
    const toggle = await screen.findByRole('button', { name: 'Switch account' })
    fireEvent.keyDown(toggle, { key: 'Enter' })
    const item = await screen.findByRole('menuitem', { name: 'Sign in to another account' })
    expect(container.contains(item)).toBe(false)
    expect(item.closest('[data-modal-inert]')?.contains(toggle)).toBe(true)
    fireEvent.keyDown(item, { key: 'Escape' })
    await waitFor(() => expect(toggle.ownerDocument.activeElement).toBe(toggle))
    expect(screen.queryByRole('menu')).toBeNull()
    expect(cloud.logout).not.toHaveBeenCalled()
    fireEvent.click(screen.getByRole('button', { name: 'Sign out' }))
    await screen.findByText('Sign in with Nous Portal')
    expect(cloud.logout).toHaveBeenCalledOnce()
  })

  it('keeps an empty Cloud team on the Portal used for browser sign-in', async () => {
    const { desktop, cloud } = lightSetup()
    cloud.status.mockResolvedValue({ signedIn: false, portalBaseUrl: 'https://portal.staging-nousresearch.com' })
    fireEvent.click(await screen.findByText('Sign in with Nous Portal'))
    fireEvent.click(await screen.findByText('Open portal'))
    expect(desktop.openExternal).toHaveBeenCalledWith('https://portal.staging-nousresearch.com/agents')
  })

  it('keeps the current team visible if Portal cannot sign out', async () => {
    const { cloud } = lightSetup()
    cloud.discover.mockResolvedValue({ agents: [], org: { name: 'Research' } })
    cloud.logout.mockResolvedValue({ ok: false, signedIn: true })
    fireEvent.click(await screen.findByText('Sign in with Nous Portal'))
    fireEvent.click(await screen.findByRole('button', { name: 'Sign out' }))
    expect(await screen.findByRole('alert')).toHaveProperty('textContent', 'Sign-out failed')
    expect(screen.getAllByText('Research').length).toBeGreaterThan(0)
    expect(screen.getByRole('button', { name: 'Refresh agent list' }).hasAttribute('disabled')).toBe(false)
  })

  it('can cancel a browser login, reuse a session, and leave an empty team without provisioning', async () => {
    const { desktop, cloud } = lightSetup()
    const pending = Promise.withResolvers<{ signedIn: boolean; cancelled: boolean; ok: boolean }>()
    cloud.login.mockReturnValueOnce(pending.promise)
    fireEvent.click(await screen.findByText('Sign in with Nous Portal'))
    await waitFor(() => expect(screen.getByRole('button', { name: 'Copy sign-in link' }).hasAttribute('disabled')).toBe(false))
    fireEvent.click(await screen.findByText('Cancel sign-in'))
    expect(cloud.cancelLogin).toHaveBeenCalledOnce()
    await act(async () => pending.resolve({ cancelled: true, signedIn: true, ok: false }))
    expect(cloud.discover).not.toHaveBeenCalled()
    cloud.status.mockResolvedValue({ signedIn: true })
    fireEvent.click(await screen.findByText('Sign in with Nous Portal'))
    expect(await screen.findByText('No cloud machines yet')).toBeTruthy()
    expect(cloud.login).toHaveBeenCalledOnce()
    expect(desktop.openExternal).not.toHaveBeenCalled()
    fireEvent.click(screen.getByText('Open portal'))
    expect(desktop.openExternal).toHaveBeenCalledWith('https://portal.nousresearch.com/agents')
    fireEvent.click(screen.getByRole('button', { name: 'Back' }))
    expect(screen.getByText('Other ways to use Hermes')).toBeTruthy()
    expect(desktop.applyConnectionConfig).not.toHaveBeenCalled()
    expect(desktop.continueBootstrapLocal).not.toHaveBeenCalled()
  })

  it('shows the remote/local choice without installer progress', async () => {
    installDesktopMock(
      bootstrapState({
        setupChoice: {
          platform: 'win32',
          activeRoot: 'C:\\Users\\me\\AppData\\Local\\hermes\\hermes-agent',
          local: 'none',
          bundled: false
        }
      })
    )

    render(<DesktopInstallOverlay />)

    expect(await screen.findByText('Set up Hermes Desktop')).toBeTruthy()
    expect(screen.getByText('Connect to existing Hermes')).toBeTruthy()
    expect(screen.getByText('Install Hermes locally')).toBeTruthy()
    expect(screen.getByText(/Will install to/i)).toBeTruthy()
    expect(screen.queryByText(/steps complete/i)).toBeNull()
    expect(screen.queryByText(/Fetching installer manifest/i)).toBeNull()
  })

  it('continues local bootstrap only when Install Hermes locally is selected', async () => {
    const desktop = installDesktopMock(
      bootstrapState({
        setupChoice: {
          platform: 'win32',
          activeRoot: 'C:\\Users\\me\\AppData\\Local\\hermes\\hermes-agent',
          local: 'none',
          bundled: false
        }
      })
    )

    render(<DesktopInstallOverlay />)

    fireEvent.click(await screen.findByText('Install Hermes locally'))

    expect(desktop.continueBootstrapLocal).toHaveBeenCalledTimes(1)
    expect(screen.getByText('Set up Hermes Desktop')).toBeTruthy()

    act(() => {
      desktop.emitBootstrapEvent({ type: 'manifest', protocolVersion: 1, stages: [] })
    })

    await waitFor(() => expect(screen.queryByText('Set up Hermes Desktop')).toBeNull())
    expect(screen.getByText(/Fetching installer manifest/i)).toBeTruthy()
  })

  it('surfaces a recoverable error when the local-bootstrap bridge is unavailable', async () => {
    const desktop = installDesktopMock(
      bootstrapState({
        setupChoice: {
          platform: 'win32',
          activeRoot: 'C:\\Users\\me\\AppData\\Local\\hermes\\hermes-agent',
          local: 'none',
          bundled: false
        }
      })
    )

    desktop.continueBootstrapLocal = undefined as never
    render(<DesktopInstallOverlay />)

    const install = (await screen.findByText('Install Hermes locally')).closest('button') as HTMLButtonElement
    fireEvent.click(install)

    expect(
      await screen.findByText('Local installation could not start. Restart Hermes Desktop and try again.')
    ).toBeTruthy()
    expect(install.disabled).toBe(false)
  })

  it('keeps the local-start error when the first snapshot commits under the click', async () => {
    const desktop = installDesktopMock(
      bootstrapState({
        setupChoice: {
          platform: 'win32',
          activeRoot: 'C:\\Users\\me\\AppData\\Local\\hermes\\hermes-agent',
          local: 'none',
          bundled: false
        }
      })
    )

    desktop.continueBootstrapLocal = undefined as never
    render(<DesktopInstallOverlay />)

    // Click the instant the choice paints, before React drains the passive
    // effect that reacts to the first snapshot. A loaded runner hits this
    // window by accident; observing the DOM directly hits it every time.
    const install = (await whenPresent('Install Hermes locally')).closest('button') as HTMLButtonElement
    fireEvent.click(install)

    await act(async () => {
      await Promise.resolve()
    })

    expect(screen.queryByText('Local installation could not start. Restart Hermes Desktop and try again.')).toBeTruthy()
  })

  it('clears a stale local-start error when a repair presents a different root', async () => {
    const desktop = installDesktopMock(
      bootstrapState({
        setupChoice: {
          platform: 'win32',
          activeRoot: 'C:\\Users\\me\\AppData\\Local\\hermes\\hermes-agent',
          local: 'none',
          bundled: false
        }
      })
    )

    desktop.continueBootstrapLocal = undefined as never
    render(<DesktopInstallOverlay />)

    fireEvent.click((await screen.findByText('Install Hermes locally')).closest('button') as HTMLButtonElement)
    expect(
      await screen.findByText('Local installation could not start. Restart Hermes Desktop and try again.')
    ).toBeTruthy()

    act(() => {
      desktop.emitBootstrapEvent({
        type: 'setup-choice',
        active: false,
        platform: 'win32',
        activeRoot: 'C:\\Users\\me\\AppData\\Local\\hermes\\hermes-agent-repaired'
      })
    })

    expect(screen.queryByText('Local installation could not start. Restart Hermes Desktop and try again.')).toBeNull()
  })

  it('returns from the remote connection form to the first-run choice', async () => {
    installDesktopMock(
      bootstrapState({
        setupChoice: { platform: 'linux', activeRoot: '/home/me/.hermes/hermes-agent', local: 'none', bundled: false }
      })
    )

    render(<DesktopInstallOverlay />)

    fireEvent.click(await screen.findByText('Connect to existing Hermes'))

    fireEvent.click(await screen.findByRole('button', { name: 'Back' }))

    expect(await screen.findByText('Set up Hermes Desktop')).toBeTruthy()
    expect(screen.getByText('Install Hermes locally')).toBeTruthy()
  })

  it('requires a successful token connection test before applying remote config', async () => {
    const desktop = installDesktopMock(
      bootstrapState({
        setupChoice: { platform: 'linux', activeRoot: '/home/me/.hermes/hermes-agent', local: 'none', bundled: false }
      })
    )

    desktop.probeConnectionConfig.mockResolvedValue({
      authMode: 'token',
      baseUrl: 'https://gateway.example.com/hermes',
      error: null,
      providers: [],
      reachable: true,
      version: '0.17.0'
    })
    desktop.testConnectionConfig.mockResolvedValue({
      baseUrl: 'https://gateway.example.com/hermes',
      ok: true,
      version: '0.17.0'
    })
    desktop.applyConnectionConfig.mockImplementation(async () => {
      desktop.emitBootstrapEvent({ type: 'dismissed' })

      return { mode: 'remote' }
    })

    render(<DesktopInstallOverlay />)

    fireEvent.click(await screen.findByText('Connect to existing Hermes'))
    fireEvent.change(await screen.findByPlaceholderText('https://gateway.example.com/hermes'), {
      target: { value: 'https://gateway.example.com/hermes' }
    })

    const apply = screen.getByText('Apply and reconnect').closest('button') as HTMLButtonElement
    expect(apply.disabled).toBe(true)

    await act(async () => {
      await new Promise(resolve => setTimeout(resolve, 550))
    })

    fireEvent.change(await screen.findByPlaceholderText('Paste session token'), {
      target: { value: 'session-secret' }
    })
    fireEvent.click(screen.getByText('Test connection'))

    await waitFor(() => {
      expect(desktop.testConnectionConfig).toHaveBeenCalledWith({
        mode: 'remote',
        remoteAuthMode: 'token',
        remoteToken: 'session-secret',
        remoteUrl: 'https://gateway.example.com/hermes'
      })
    })

    await screen.findByText('Connected to https://gateway.example.com/hermes (0.17.0).')
    expect(apply.disabled).toBe(false)

    fireEvent.click(screen.getByText('Apply and reconnect'))

    await waitFor(() => {
      expect(desktop.applyConnectionConfig).toHaveBeenCalledWith({
        mode: 'remote',
        remoteAuthMode: 'token',
        remoteToken: 'session-secret',
        remoteUrl: 'https://gateway.example.com/hermes'
      })
    })
    await waitFor(() => expect(screen.queryByText('Gateway URL')).toBeNull())
  })

  it('restores remote apply controls when applying the tested connection fails', async () => {
    const desktop = installDesktopMock(
      bootstrapState({
        setupChoice: { platform: 'linux', activeRoot: '/home/me/.hermes/hermes-agent', local: 'none', bundled: false }
      })
    )

    desktop.probeConnectionConfig.mockResolvedValue({
      authMode: 'token',
      baseUrl: 'https://gateway.example.com/hermes',
      error: null,
      providers: [],
      reachable: true,
      version: '0.17.0'
    })
    desktop.testConnectionConfig.mockResolvedValue({
      baseUrl: 'https://gateway.example.com/hermes',
      ok: true,
      version: '0.17.0'
    })
    desktop.applyConnectionConfig.mockRejectedValue(new Error('remote apply failed'))

    render(<DesktopInstallOverlay />)

    fireEvent.click(await screen.findByText('Connect to existing Hermes'))
    fireEvent.change(await screen.findByPlaceholderText('https://gateway.example.com/hermes'), {
      target: { value: 'https://gateway.example.com/hermes' }
    })

    await act(async () => {
      await new Promise(resolve => setTimeout(resolve, 550))
    })

    fireEvent.change(await screen.findByPlaceholderText('Paste session token'), {
      target: { value: 'session-secret' }
    })
    fireEvent.click(screen.getByText('Test connection'))
    await screen.findByText('Connected to https://gateway.example.com/hermes (0.17.0).')

    const apply = screen.getByText('Apply and reconnect').closest('button') as HTMLButtonElement
    fireEvent.click(apply)

    expect(await screen.findByText('remote apply failed')).toBeTruthy()
    expect(apply.disabled).toBe(false)
  })

  it('signs in, tests, and applies a password-style remote gateway', async () => {
    const desktop = installDesktopMock(
      bootstrapState({
        setupChoice: { platform: 'linux', activeRoot: '/home/me/.hermes/hermes-agent', local: 'none', bundled: false }
      })
    )

    desktop.probeConnectionConfig.mockResolvedValue({
      authMode: 'oauth',
      baseUrl: 'https://gateway.example.com/hermes',
      error: null,
      providers: [{ displayName: 'Username & Password', name: 'password', supportsPassword: true }],
      reachable: true,
      version: '0.17.0'
    })
    desktop.oauthLoginConnectionConfig.mockResolvedValue({
      baseUrl: 'https://gateway.example.com/hermes',
      connected: true,
      ok: true
    })
    desktop.testConnectionConfig.mockResolvedValue({
      baseUrl: 'https://gateway.example.com/hermes',
      ok: true,
      version: null
    })
    desktop.applyConnectionConfig.mockResolvedValue({ mode: 'remote' })

    render(<DesktopInstallOverlay />)

    fireEvent.click(await screen.findByText('Connect to existing Hermes'))
    fireEvent.change(await screen.findByPlaceholderText('https://gateway.example.com/hermes'), {
      target: { value: 'https://gateway.example.com/hermes' }
    })

    await act(async () => {
      await new Promise(resolve => setTimeout(resolve, 550))
    })

    expect(screen.queryByText('Sign in with Username & Password')).toBeNull()
    fireEvent.click(await screen.findByText('Sign in'))

    await waitFor(() => {
      expect(desktop.oauthLoginConnectionConfig).toHaveBeenCalledWith('https://gateway.example.com/hermes')
    })

    fireEvent.click(screen.getByText('Test connection'))

    await waitFor(() => {
      expect(desktop.testConnectionConfig).toHaveBeenCalledWith({
        mode: 'remote',
        remoteAuthMode: 'oauth',
        remoteToken: undefined,
        remoteUrl: 'https://gateway.example.com/hermes'
      })
    })

    await screen.findByText('Connected to https://gateway.example.com/hermes.')
    const apply = screen.getByText('Apply and reconnect').closest('button') as HTMLButtonElement
    expect(apply.disabled).toBe(false)
    fireEvent.click(apply)

    await waitFor(() => {
      expect(desktop.applyConnectionConfig).toHaveBeenCalledWith({
        mode: 'remote',
        remoteAuthMode: 'oauth',
        remoteToken: undefined,
        remoteUrl: 'https://gateway.example.com/hermes'
      })
    })
  })

  it('does not authorize a new URL with an old login result or save before Apply', async () => {
    const desktop = installDesktopMock(
      bootstrapState({
        setupChoice: { platform: 'linux', activeRoot: '/tmp/hermes', local: 'none', bundled: false }
      })
    )

    const saveConnectionConfig = vi.fn()
    Object.assign(desktop, { saveConnectionConfig })
    desktop.probeConnectionConfig.mockResolvedValue({
      authMode: 'oauth',
      baseUrl: 'https://a.example',
      reachable: true,
      providers: [],
      error: null,
      version: null
    })
    let finishLogin!: (value: { connected: boolean }) => void
    desktop.oauthLoginConnectionConfig.mockReturnValueOnce(
      new Promise<{ connected: boolean }>(resolve => {
        finishLogin = resolve
      })
    )
    render(<DesktopInstallOverlay />)
    fireEvent.click(await screen.findByText('Connect to existing Hermes'))
    const url = screen.getByPlaceholderText('https://gateway.example.com/hermes')
    fireEvent.change(url, { target: { value: 'https://a.example' } })
    fireEvent.click(await screen.findByRole('button', { name: /Sign in with/ }))
    await waitFor(() => expect(desktop.oauthLoginConnectionConfig).toHaveBeenCalledWith('https://a.example'))
    fireEvent.change(url, { target: { value: 'https://b.example' } })
    await waitFor(() => expect(desktop.probeConnectionConfig).toHaveBeenCalledWith('https://b.example'))
    await act(async () => finishLogin({ connected: true }))
    fireEvent.click(screen.getByText('Test connection'))
    expect(desktop.testConnectionConfig).not.toHaveBeenCalled()
    expect(saveConnectionConfig).not.toHaveBeenCalled()
    expect(desktop.applyConnectionConfig).not.toHaveBeenCalled()
    fireEvent.click(screen.getByText('Back'))
    fireEvent.click(await screen.findByText('Install Hermes locally'))
    expect(desktop.continueBootstrapLocal).toHaveBeenCalledTimes(1)
    expect(saveConnectionConfig).not.toHaveBeenCalled()
  })

  it('offers remote connection from the unsupported packaged install screen', async () => {
    const desktop = installDesktopMock(
      bootstrapState({
        unsupportedPlatform: {
          platform: 'darwin',
          activeRoot: '/Users/me/.hermes/hermes-agent',
          installCommand: 'curl -fsSL https://example.invalid/install.sh | sh',
          docsUrl: 'https://example.invalid/docs'
        }
      })
    )

    render(<DesktopInstallOverlay />)

    expect(await screen.findByText('Hermes needs a one-time install')).toBeTruthy()

    fireEvent.click(screen.getByText('Connect existing'))

    desktop.probeConnectionConfig.mockResolvedValue({
      authMode: 'token',
      baseUrl: 'https://gateway.example.com/hermes',
      error: null,
      providers: [],
      reachable: true,
      version: '0.17.0'
    })
    desktop.testConnectionConfig.mockResolvedValue({
      baseUrl: 'https://gateway.example.com/hermes',
      ok: true,
      version: '0.17.0'
    })
    desktop.applyConnectionConfig.mockImplementation(async () => {
      desktop.emitBootstrapEvent({ type: 'dismissed' })

      return { mode: 'remote' }
    })

    fireEvent.change(screen.getByPlaceholderText('https://gateway.example.com/hermes'), {
      target: { value: 'https://gateway.example.com/hermes' }
    })

    await act(async () => {
      await new Promise(resolve => setTimeout(resolve, 550))
    })

    fireEvent.change(await screen.findByPlaceholderText('Paste session token'), {
      target: { value: 'session-secret' }
    })
    fireEvent.click(screen.getByText('Test connection'))
    await screen.findByText('Connected to https://gateway.example.com/hermes (0.17.0).')
    fireEvent.click(screen.getByText('Apply and reconnect'))

    await waitFor(() => expect(screen.queryByText('Gateway URL')).toBeNull())
    expect(screen.queryByText('Hermes needs a one-time install')).toBeNull()
  })

  it('dismisses a cancelled/failed install via the footer Close button, without reloading or resetting bootstrap', async () => {
    const desktop = installDesktopMock(bootstrapState({ error: 'cancelled by user' }))

    render(<DesktopInstallOverlay />)

    expect(await screen.findByText('Installation failed')).toBeTruthy()

    fireEvent.click(screen.getByText('Close'))

    await waitFor(() => expect(screen.queryByText('Installation failed')).toBeNull())
    expect(desktop.resetBootstrap).not.toHaveBeenCalled()
  })

  it('dismisses a failed install on Escape', async () => {
    installDesktopMock(bootstrapState({ error: 'cancelled by user' }))

    render(<DesktopInstallOverlay />)

    expect(await screen.findByText('Installation failed')).toBeTruthy()

    // The Escape listener is bound in a passive effect that can flush after the failed state is
    // already painted; a key landing in that gap is (correctly) ignored, so press until it is heard.
    await waitFor(() => {
      fireEvent.keyDown(window, { key: 'Escape' })
      expect(screen.queryByText('Installation failed')).toBeNull()
    })
  })
})

it.each([
  ['installed', false, 'Use Hermes on this computer', /already installed here/i, false],
  ['bundled', true, 'Use Hermes on this computer', /included with this app/i, false],
  [undefined, false, 'Install Hermes locally', /Will install to/i, true]
] as const)(
  'local presentation for %s (including old backends)',
  async (
    local: 'installed' | 'bundled' | undefined,
    bundled: boolean,
    title: string,
    description: RegExp,
    footer: boolean
  ): Promise<void> => {
    const state: DesktopBootstrapState = bootstrapState({
      setupChoice: { platform: 'win32', activeRoot: 'C:\\Hermes', local: local ?? 'none', bundled }
    })

    if (local === undefined && state.setupChoice) {
      Reflect.deleteProperty(state.setupChoice, 'local')
    }

    installDesktopMock(state)
    render(<DesktopInstallOverlay />)
    expect(await screen.findByText(title)).toBeTruthy()
    expect(screen.getByText(description)).toBeTruthy()
    expect(screen.queryByText(/Will install to/i) !== null).toBe(footer)

    if (!footer) {
      expect(screen.queryByText('Install Hermes locally')).toBeNull()
    }
  }
)
