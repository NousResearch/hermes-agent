// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { DesktopConnectionConfig } from '@/global'
import { en } from '@/i18n/en'

import {
  fastProxySignInFromNotification,
  isProxyReauthFailure,
  proxyReauthIdentity,
  readWindowConnectionConfig,
  signInProxyConnection
} from './boot-failure-proxy-signin'

const { clearSidebarSnapshotsMock, notifyErrorMock, notifyMock } = vi.hoisted(() => ({
  clearSidebarSnapshotsMock: vi.fn(),
  notifyErrorMock: vi.fn(),
  notifyMock: vi.fn()
}))

vi.mock('@/store/notifications', async importOriginal => ({
  ...(await importOriginal<any>()),
  notify: notifyMock,
  notifyError: notifyErrorMock
}))

vi.mock('@/store/sidebar-snapshot', () => ({
  clearAllSidebarSnapshots: clearSidebarSnapshotsMock
}))

function config(overrides: Partial<DesktopConnectionConfig> = {}): DesktopConnectionConfig {
  return {
    envOverride: false,
    mode: 'remote',
    profile: null,
    remoteAuthMode: 'proxy',
    remoteOauthConnected: false,
    remoteTokenPreview: null,
    remoteTokenSet: false,
    secureTokenStorage: true,
    remoteTokenPlainText: false,
    remoteUrl: 'https://gateway.example/hermes',
    cloudOrg: '',
    sshHost: '',
    sshUser: '',
    sshPort: null,
    sshKeyPath: '',
    sshRemoteHermesPath: '',
    sshRemoteProfile: '',
    ...overrides
  }
}

const originalLocation = Object.getOwnPropertyDescriptor(window, 'location')

beforeEach(() => {
  vi.clearAllMocks()
})

afterEach(() => {
  if (originalLocation) {
    Object.defineProperty(window, 'location', originalLocation)
  }
})

describe('readWindowConnectionConfig', () => {
  it('prefers the window route getter over the legacy connection getter', async () => {
    const windowConfig = config({ connectionId: 'ks-infra', connectionLabel: 'ks-infra' })
    const legacy = config({ mode: 'local', remoteUrl: '' })
    const desktop = {
      getConnectionConfig: vi.fn(async () => legacy),
      getWindowConnectionConfig: vi.fn(async () => windowConfig)
    } as unknown as Window['hermesDesktop']

    await expect(readWindowConnectionConfig(desktop)).resolves.toEqual(windowConfig)
    expect(desktop.getWindowConnectionConfig).toHaveBeenCalledTimes(1)
    expect(desktop.getConnectionConfig).not.toHaveBeenCalled()
  })

  it('falls back to getConnectionConfig when the window getter is absent', async () => {
    const legacy = config({ remoteAuthMode: 'oauth' })
    const desktop = { getConnectionConfig: vi.fn(async () => legacy) } as unknown as Window['hermesDesktop']

    await expect(readWindowConnectionConfig(desktop)).resolves.toEqual(legacy)
  })

  it('swallows IPC errors and missing bridges as null', async () => {
    const failing = {
      getWindowConnectionConfig: vi.fn(async () => {
        throw new Error('ipc failed')
      }),
      getConnectionConfig: vi.fn(async () => config())
    } as unknown as Window['hermesDesktop']

    await expect(readWindowConnectionConfig(failing)).resolves.toBeNull()
    await expect(readWindowConnectionConfig(null)).resolves.toBeNull()
    await expect(readWindowConnectionConfig({} as Window['hermesDesktop'])).resolves.toBeNull()
  })
})

describe('proxyReauthIdentity', () => {
  it('carries the registry id and label, omitting an undefined label', () => {
    expect(proxyReauthIdentity(config({ connectionId: 'ks-infra', connectionLabel: 'ks-infra' }))).toEqual({
      connectionId: 'ks-infra',
      kind: 'remote',
      label: 'ks-infra'
    })
    expect(proxyReauthIdentity(config())).toEqual({ connectionId: null, kind: 'remote' })
  })
})

describe('isProxyReauthFailure', () => {
  it('recognizes the generic expired-session boot error for a proxy connection', () => {
    const proxy = config({ remoteOauthConnected: true })

    expect(
      isProxyReauthFailure(
        proxy,
        new Error(
          "Error invoking remote method 'hermes:connection': Error: Your remote gateway session has expired. Open Settings → Machines and click \"Sign in\" again."
        )
      )
    ).toBe(true)
    expect(isProxyReauthFailure(proxy, '401: Auth proxy sign-in required (HTTP 302).')).toBe(true)
    expect(isProxyReauthFailure(config({ mode: 'cloud', remoteOauthConnected: true }), 'Your remote gateway session has expired.')).toBe(true)
  })

  it('is false for non-proxy, non-remote, or non-auth failures', () => {
    expect(
      isProxyReauthFailure(config({ remoteAuthMode: 'oauth', remoteOauthConnected: true }), 'Your remote gateway session has expired.')
    ).toBe(false)
    expect(isProxyReauthFailure(config({ remoteAuthMode: 'token' }), 'Your remote gateway session has expired.')).toBe(false)
    expect(isProxyReauthFailure(config({ mode: 'local' }), 'Your remote gateway session has expired.')).toBe(false)
    expect(isProxyReauthFailure(null, 'Your remote gateway session has expired.')).toBe(false)
    expect(isProxyReauthFailure(config({ remoteOauthConnected: true }), 'Python exploded')).toBe(false)
    expect(isProxyReauthFailure(null, undefined)).toBe(false)
  })

  it('keeps disconnected proxy timeout/transport failures on the retry path', () => {
    const disconnected = config({ remoteOauthConnected: false })

    for (const error of [
      'Timed out minting the gateway WebSocket URL',
      'Could not reach the remote Hermes gateway while refreshing its WebSocket ticket. Try reconnecting.',
      'Hermes backend did not become ready: timeout'
    ]) {
      expect(isProxyReauthFailure(disconnected, error), error).toBe(false)
    }
  })
})

describe('signInProxyConnection', () => {
  it('logs out and then logs in with the proxy identity and auth mode', async () => {
    const logout = vi.fn(async () => ({ ok: true, connected: false }))
    const login = vi.fn(async () => ({ ok: true, connected: true }))
    const desktop = { oauthLoginConnectionConfig: login, oauthLogoutConnectionConfig: logout } as unknown as Window['hermesDesktop']

    await signInProxyConnection(config({ connectionId: 'ks-infra', connectionLabel: 'ks-infra' }), desktop)

    const expectedOptions = { connectionId: 'ks-infra', kind: 'remote', label: 'ks-infra', authMode: 'proxy' }

    expect(logout).toHaveBeenCalledExactlyOnceWith('https://gateway.example/hermes', expectedOptions)
    expect(login).toHaveBeenCalledExactlyOnceWith('https://gateway.example/hermes', expectedOptions)
    expect(logout.mock.invocationCallOrder[0]).toBeLessThan(login.mock.invocationCallOrder[0])
    expect(clearSidebarSnapshotsMock).toHaveBeenCalledTimes(1)
  })
})

describe('fastProxySignInFromNotification', () => {
  function stubReload() {
    const reload = vi.fn()

    Object.defineProperty(window, 'location', {
      configurable: true,
      value: { ...window.location, reload }
    })

    return reload
  }

  it('notifies success and reloads after a connected sign-in', async () => {
    const reload = stubReload()
    const desktop = {
      oauthLoginConnectionConfig: vi.fn(async () => ({ ok: true, connected: true })),
      oauthLogoutConnectionConfig: vi.fn(async () => ({ ok: true, connected: false }))
    } as unknown as Window['hermesDesktop']

    await fastProxySignInFromNotification(config({ connectionId: 'ks-infra', connectionLabel: 'ks-infra' }), desktop)

    expect(notifyMock).toHaveBeenCalledWith({
      kind: 'success',
      title: en.boot.failure.signedInTitle,
      message: en.boot.failure.signedInMessage
    })
    expect(reload).toHaveBeenCalledTimes(1)
  })

  it('is quiet when the proxy login is cancelled', async () => {
    const reload = stubReload()
    const desktop = {
      oauthLoginConnectionConfig: vi.fn(async () => ({ ok: false, cancelled: true, connected: false })),
      oauthLogoutConnectionConfig: vi.fn(async () => ({ ok: true, connected: false }))
    } as unknown as Window['hermesDesktop']

    await fastProxySignInFromNotification(config(), desktop)

    expect(notifyMock).not.toHaveBeenCalled()
    expect(notifyErrorMock).not.toHaveBeenCalled()
    expect(reload).not.toHaveBeenCalled()
  })

  it('warns with the login error when sign-in does not complete', async () => {
    const reload = stubReload()
    const desktop = {
      oauthLoginConnectionConfig: vi.fn(async () => ({ ok: true, connected: false, error: 'window closed early' })),
      oauthLogoutConnectionConfig: vi.fn(async () => ({ ok: true, connected: false }))
    } as unknown as Window['hermesDesktop']

    await fastProxySignInFromNotification(config(), desktop)

    expect(notifyMock).toHaveBeenCalledWith({
      kind: 'warning',
      title: en.boot.failure.signInIncompleteTitle,
      message: `${en.boot.failure.signInIncompleteMessage}: window closed early`
    })
    expect(reload).not.toHaveBeenCalled()
  })

  it('reports a thrown IPC failure through notifyError', async () => {
    const failure = new Error('login window failed')
    const desktop = {
      oauthLoginConnectionConfig: vi.fn(),
      oauthLogoutConnectionConfig: vi.fn(async () => {
        throw failure
      })
    } as unknown as Window['hermesDesktop']

    await fastProxySignInFromNotification(config(), desktop)

    expect(notifyErrorMock).toHaveBeenCalledWith(failure, en.boot.failure.signInFailed)
  })
})
