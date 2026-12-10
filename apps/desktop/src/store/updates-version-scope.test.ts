// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { setApiRequestConnection, setApiRequestProfile } from '@/api/client'
import type { DesktopVersionInfo } from '@/global'

const storage = new Map<string, string>()

vi.mock('@/lib/storage', () => ({
  persistBoolean: (key: string, value: boolean) => {
    storage.set(key, String(value))
  },
  persistString: (key: string, value: null | string) => {
    if (value === null) {
      storage.delete(key)
    } else {
      storage.set(key, value)
    }
  },
  // store/session persists its exact owner hints through the JSON helpers.
  readJson: (key: string) => {
    const value = storage.get(key)

    try {
      return value === undefined ? null : JSON.parse(value)
    } catch {
      return null
    }
  },
  writeJson: (key: string, value: unknown) => {
    if (value === null) {
      storage.delete(key)
    } else {
      storage.set(key, JSON.stringify(value))
    }
  },
  storedBoolean: (key: string, fallback: boolean) => {
    const value = storage.get(key)

    return value === undefined ? fallback : value === 'true'
  },
  storedString: (key: string) => storage.get(key) ?? null
}))

// Import-safety stubs: updates.ts pulls these modules in at load time.
vi.mock('@/store/notifications', () => ({ notify: vi.fn(), dismissNotification: vi.fn() }))
// The metrics pipeline reads the storage this file mocks; these tests are about version scope.
vi.mock('@/store/ia-metrics', () => ({ recordIaAction: vi.fn() }))

// The real connections store drags in the profile/gateway-switch graph.
const { atom: registryAtom } = await import('nanostores')
const $mockConnectionsRegistry = registryAtom<unknown>(null)

vi.mock('@/store/connections', () => ({
  $connectionsRegistry: $mockConnectionsRegistry,
  refreshConnectionsRegistry: () => Promise.resolve($mockConnectionsRegistry.get())
}))

const setHermesUpdateChannel = vi.fn()
vi.mock('@/hermes', () => ({
  checkHermesUpdate: vi.fn(),
  setHermesUpdateChannel,
  updateHermes: vi.fn(),
  getActionStatus: vi.fn()
}))
vi.mock('@/store/gateway-reconnect', () => ({ reconnectGateway: vi.fn() }))

const {
  $backendUpdateStatus,
  $desktopVersion,
  refreshDesktopVersion,
  setBackendUpdateChannel,
  startUpdatePoller,
  stopUpdatePoller
} = await import('./updates')

const { setConnection } = await import('./session')

const setRemote = (on: boolean) =>
  setConnection({
    baseUrl: 'http://box:9119',
    isFullscreen: false,
    mode: on ? 'remote' : 'local',
    nativeOverlayWidth: 0,
    token: 't',
    wsUrl: 'ws://box:9119',
    logs: [],
    windowButtonPosition: null
  })

describe('desktop version follows the request scope', () => {
  let getVersion: ReturnType<typeof vi.fn>

  const info = (appVersion: string): DesktopVersionInfo =>
    ({ appVersion, electronVersion: '40', nodeVersion: '26', platform: 'linux', hermesRoot: '' }) as DesktopVersionInfo

  beforeEach(() => {
    setRemote(false)
    setApiRequestConnection(null)
    setApiRequestProfile(null)
    $desktopVersion.set(null)
    getVersion = vi.fn().mockResolvedValue(info('1.0.0'))
    Object.defineProperty(window, 'hermesDesktop', {
      configurable: true,
      value: {
        getVersion,
        updates: { check: vi.fn().mockResolvedValue({ supported: false }), onProgress: vi.fn(() => () => {}) }
      },
      writable: true
    })
    stopUpdatePoller()
  })

  afterEach(() => {
    stopUpdatePoller()
    setApiRequestConnection(null)
    setApiRequestProfile(null)
    $desktopVersion.set(null)
  })

  it('re-fetches when switching from a remote connection back to local', async () => {
    setRemote(true)
    setApiRequestConnection('remote-box')
    startUpdatePoller()
    await vi.waitFor(() => expect(getVersion).toHaveBeenCalled())
    getVersion.mockClear()
    getVersion.mockResolvedValue(info('0.22.1+72'))

    setApiRequestConnection('local')
    setRemote(false)

    await vi.waitFor(() => expect(getVersion).toHaveBeenCalledWith(expect.objectContaining({ connectionId: 'local' })))
    await vi.waitFor(() => expect($desktopVersion.get()?.appVersion).toBe('0.22.1+72'))
  })

  it('re-fetches when only the profile changes on the same connection', async () => {
    setApiRequestConnection('remote-box')
    setRemote(true)
    startUpdatePoller()
    await vi.waitFor(() => expect(getVersion).toHaveBeenCalled())
    getVersion.mockClear()

    setApiRequestProfile('work')

    await vi.waitFor(() =>
      expect(getVersion).toHaveBeenCalledWith(expect.objectContaining({ connectionId: 'remote-box', profile: 'work' }))
    )
  })

  it('keeps the newest reply when two same-scope requests resolve out of order', async () => {
    setApiRequestConnection('remote-box')
    setRemote(true)

    let releaseOld: (value: DesktopVersionInfo) => void = () => {}
    getVersion.mockReset()
    getVersion
      .mockImplementationOnce(() => new Promise<DesktopVersionInfo>(resolve => (releaseOld = resolve)))
      .mockResolvedValueOnce(info('newer'))

    const older = refreshDesktopVersion()
    expect(await refreshDesktopVersion()).toEqual(info('newer'))

    releaseOld(info('older'))
    expect(await older).toBeNull()
    expect($desktopVersion.get()?.appVersion).toBe('newer')
  })

  it('drops a reply whose scope changed in flight even when nothing re-requests', async () => {
    setApiRequestConnection('remote-box')
    setRemote(true)

    let release: (value: DesktopVersionInfo) => void = () => {}
    getVersion.mockReset()
    getVersion.mockImplementationOnce(() => new Promise<DesktopVersionInfo>(resolve => (release = resolve)))

    const pending = refreshDesktopVersion()
    setApiRequestProfile('work')
    release(info('old-profile'))

    expect(await pending).toBeNull()
    expect($desktopVersion.get()).toBeNull()
  })

  it('ignores a slower reply from a request superseded by a profile switch', async () => {
    setApiRequestConnection('remote-box')
    setRemote(true)
    startUpdatePoller()
    await vi.waitFor(() => expect(getVersion).toHaveBeenCalled())

    let releaseOld: (value: DesktopVersionInfo) => void = () => {}
    getVersion.mockReset()
    getVersion
      .mockImplementationOnce(() => new Promise<DesktopVersionInfo>(resolve => (releaseOld = resolve)))
      .mockResolvedValue(info('new-profile'))

    const stale = refreshDesktopVersion()
    setApiRequestProfile('work')
    await vi.waitFor(() => expect($desktopVersion.get()?.appVersion).toBe('new-profile'))

    releaseOld(info('old-profile'))
    expect(await stale).toBeNull()
    expect($desktopVersion.get()?.appVersion).toBe('new-profile')
  })
})

describe('setBackendUpdateChannel', () => {
  beforeEach(() => {
    vi.clearAllMocks()
    setRemote(false)
    setApiRequestConnection(null)
    setApiRequestProfile(null)
    $backendUpdateStatus.set(null)
  })

  it('persists the channel for the active remote target and drops stale replies after a connection switch', async () => {
    setApiRequestConnection('box-a')
    setRemote(true)

    setHermesUpdateChannel.mockResolvedValueOnce({
      install_method: 'git',
      current_version: '0.24.0',
      behind: 0,
      update_available: false,
      can_apply: true,
      channel: 'canary',
      branch: null,
      channel_selectable: true,
      update_command: 'hermes update',
      message: "You're on the latest version."
    })

    const saved = await setBackendUpdateChannel('canary')
    expect(setHermesUpdateChannel).toHaveBeenCalledWith('canary')
    expect(saved.channel).toBe('canary')
    expect(saved.channelSelectable).toBe(true)
    expect($backendUpdateStatus.get()?.channel).toBe('canary')

    // Switching remote targets mid-flight must prevent the older host's reply from overwriting the active host.
    let releaseStale!: (value: unknown) => void
    setHermesUpdateChannel.mockImplementationOnce(() => new Promise(resolve => (releaseStale = resolve)))
    const inFlight = setBackendUpdateChannel('stable')
    setConnection({
      baseUrl: 'http://box-b:9119',
      connectionId: 'box-b',
      isFullscreen: false,
      mode: 'remote',
      nativeOverlayWidth: 0,
      token: 't',
      wsUrl: 'ws://box-b:9119',
      logs: [],
      windowButtonPosition: null
    })
    $backendUpdateStatus.set({ supported: true, branch: 'main', channelSelectable: true })

    releaseStale({
      install_method: 'git',
      current_version: '0.23.6',
      behind: 0,
      update_available: false,
      can_apply: true,
      channel: 'stable',
      branch: null,
      channel_selectable: true,
      update_command: 'hermes update',
      message: "You're on the latest version."
    })
    await inFlight

    expect($backendUpdateStatus.get()?.branch).toBe('main')
    expect($backendUpdateStatus.get()?.channel).toBeUndefined()
  })

  it('refuses local mode and Hermes Cloud backends without calling the HTTP endpoint', async () => {
    await expect(setBackendUpdateChannel('canary')).rejects.toThrow(/cannot change its update channel/i)

    setConnection({
      baseUrl: 'https://lab.agents.nousresearch.com',
      isFullscreen: false,
      mode: 'remote',
      remoteKind: 'cloud',
      nativeOverlayWidth: 0,
      token: 't',
      wsUrl: 'wss://lab.agents.nousresearch.com',
      logs: [],
      windowButtonPosition: null
    })
    await expect(setBackendUpdateChannel('canary')).rejects.toThrow(/cannot change its update channel/i)
    expect(setHermesUpdateChannel).not.toHaveBeenCalled()
  })
})
