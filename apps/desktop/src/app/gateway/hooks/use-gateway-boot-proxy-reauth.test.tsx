import { act, cleanup, render } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import type { DesktopConnectionConfig } from '@/global'
import { en } from '@/i18n/en'
import { $desktopBoot } from '@/store/boot'
import { closeSecondaryGateways } from '@/store/gateway'
import { notifyError } from '@/store/notifications'
import { $activeGatewayProfile } from '@/store/profile'
import { $connection, $gatewayState } from '@/store/session'

import { FakeWebSocket } from '../../../test/fake-gateway-socket'

import { takeGatewaySurvivor } from './gateway-hmr-survivor'
import { useGatewayBoot } from './use-gateway-boot'

// A boot/soft-switch failure on an Auth proxy connection must offer the
// one-click "Sign in again" toast action, detected from the window's active
// registry-scoped connection even when the legacy v1 config reads local.

vi.mock(import('@/store/notifications'), async importOriginal => ({
  ...(await importOriginal()),
  notifyError: vi.fn()
}))

vi.mock(import('@/store/terminal-backend-warning'), () => ({
  warnIfTerminalBackendUnavailable: vi.fn(async () => false)
}))

const primaryConn = {
  authMode: 'proxy' as const,
  baseUrl: 'https://ks-infra.example/hermes',
  connectionId: 'ks-infra',
  profile: 'default',
  token: '',
  wsUrl: 'wss://ks-infra.example/hermes/api/ws'
}

const expiredError = new Error(
  "Error invoking remote method 'hermes:connection': Error: Your remote gateway session has expired. Open Settings → Machines and click \"Sign in\" again."
)

const legacyLocal = {
  cloudOrg: '',
  envOverride: false,
  mode: 'local',
  profile: null,
  remoteAuthMode: 'token',
  remoteOauthConnected: false,
  remoteTokenPlainText: false,
  remoteTokenPreview: null,
  remoteTokenSet: false,
  remoteUrl: '',
  secureTokenStorage: true,
  sshHost: '',
  sshKeyPath: '',
  sshPort: null,
  sshRemoteHermesPath: '',
  sshRemoteProfile: '',
  sshUser: ''
} as unknown as DesktopConnectionConfig

function proxyConfig(overrides: Partial<DesktopConnectionConfig> = {}): DesktopConnectionConfig {
  return {
    ...legacyLocal,
    connectionId: 'ks-infra',
    connectionLabel: 'ks-infra',
    mode: 'remote',
    remoteAuthMode: 'proxy',
    remoteOauthConnected: true,
    remoteUrl: 'https://ks-infra.example/hermes',
    ...overrides
  }
}

let connectionApplied: null | (() => void) = null

function fakeDesktop() {
  const unsubscribe = () => () => undefined

  return {
    getConnection: vi.fn(async (): Promise<typeof primaryConn> => primaryConn),
    getConnectionConfig: vi.fn(async () => legacyLocal),
    getGatewayWsUrl: vi.fn(async (conn?: { wsUrl?: string }) => conn?.wsUrl ?? primaryConn.wsUrl),
    getWindowConnectionConfig: vi.fn(async (): Promise<DesktopConnectionConfig> => proxyConfig()),
    getBootProgress: vi.fn(async () => ({
      error: null,
      fakeMode: false,
      message: '',
      phase: 'init',
      progress: 0,
      retryable: false,
      running: true,
      timestamp: Date.now()
    })),
    onBootProgress: vi.fn(unsubscribe),
    onBackendExit: vi.fn(unsubscribe),
    onConnectionApplied: vi.fn((callback: () => void) => {
      connectionApplied = callback

      return () => {
        connectionApplied = null
      }
    }),
    onPowerResume: vi.fn(unsubscribe),
    revalidateConnection: vi.fn(async () => ({ ok: true, rebuilt: false })),
    onWindowStateChanged: vi.fn(unsubscribe),
    profile: { get: vi.fn(async () => ({ profile: 'default' })) }
  }
}

function Harness() {
  useGatewayBoot({
    beforeConnectionSwitch: () => undefined,
    handleGatewayEvent: () => undefined,
    handleServerRequest: () => false,
    onConnectionReady: () => undefined,
    onGatewayReady: () => undefined,
    refreshHermesConfig: async () => undefined,
    refreshSessions: async () => undefined
  })

  return null
}

function closeSurvivor() {
  try {
    takeGatewaySurvivor()?.gateway.close()
  } catch {
    // ignore
  }
}

const originalWebSocket = globalThis.WebSocket

beforeEach(() => {
  closeSurvivor()
  closeSecondaryGateways()
  $activeGatewayProfile.set('default')
  $connection.set(null)
  vi.useFakeTimers()
  FakeWebSocket.mode = 'open'
  FakeWebSocket.instances = []
  FakeWebSocket.pingMode = 'pong'
  connectionApplied = null
  vi.mocked(notifyError).mockReset()
  ;(globalThis as { WebSocket: unknown }).WebSocket = FakeWebSocket
  $gatewayState.set('idle')
  $desktopBoot.set({
    error: null,
    fakeMode: false,
    message: '',
    phase: 'init',
    progress: 0,
    running: true,
    timestamp: Date.now(),
    visible: true
  })
})

afterEach(() => {
  cleanup()
  closeSurvivor()
  closeSecondaryGateways()
  $connection.set(null)
  vi.useRealTimers()
  ;(globalThis as { WebSocket: unknown }).WebSocket = originalWebSocket
  delete (window as { hermesDesktop?: unknown }).hermesDesktop
})

async function flushAsync() {
  await act(async () => {
    await vi.advanceTimersByTimeAsync(0)
  })
}

it('boot(): an expired proxy session reads the window route and offers Sign in again on the toast', async () => {
  const desktop = fakeDesktop()

  desktop.getConnection.mockRejectedValueOnce(expiredError)
  ;(window as { hermesDesktop?: unknown }).hermesDesktop = desktop

  render(<Harness />)
  await flushAsync()

  expect(desktop.getWindowConnectionConfig).toHaveBeenCalled()
  expect(notifyError).toHaveBeenCalledTimes(1)
  const [, , options] = vi.mocked(notifyError).mock.calls[0] as [unknown, string, { action?: { label: string } }]
  expect(options?.action?.label).toBe(en.boot.errors.signInAgain)
  expect(typeof (options?.action as { onClick?: unknown } | undefined)?.onClick).toBe('function')
})

it('softSwitch(): a proxy switch failure also offers Sign in again on the toast', async () => {
  const desktop = fakeDesktop()
  ;(window as { hermesDesktop?: unknown }).hermesDesktop = desktop

  render(<Harness />)
  await flushAsync()
  expect($gatewayState.get()).toBe('open')

  desktop.getConnection.mockRejectedValueOnce(expiredError)
  await act(async () => {
    connectionApplied?.()
    await vi.advanceTimersByTimeAsync(0)
  })

  expect(notifyError).toHaveBeenCalledTimes(1)
  const [, , options] = vi.mocked(notifyError).mock.calls[0] as [unknown, string, { action?: { label: string } }]
  expect(options?.action?.label).toBe(en.boot.errors.signInAgain)
})

it('does not add the action for an OAuth window connection with the same expired message', async () => {
  const desktop = fakeDesktop()

  desktop.getConnection.mockRejectedValueOnce(expiredError)
  desktop.getWindowConnectionConfig.mockResolvedValue(proxyConfig({ remoteAuthMode: 'oauth' }))
  ;(window as { hermesDesktop?: unknown }).hermesDesktop = desktop

  render(<Harness />)
  await flushAsync()

  expect(notifyError).toHaveBeenCalledTimes(1)
  expect(notifyError).toHaveBeenCalledWith(expiredError, expect.any(String))
  expect(vi.mocked(notifyError).mock.calls[0]).toHaveLength(2)
})

it('does not add the action for a proxy connection whose failure is unrelated to auth', async () => {
  const desktop = fakeDesktop()
  ;(window as { hermesDesktop?: unknown }).hermesDesktop = desktop

  render(<Harness />)
  await flushAsync()

  const failure = new Error('switch setup failed')
  desktop.getConnection.mockRejectedValueOnce(failure)
  await act(async () => {
    connectionApplied?.()
    await vi.advanceTimersByTimeAsync(0)
  })

  expect(notifyError).toHaveBeenCalledTimes(1)
  expect(notifyError).toHaveBeenCalledWith(failure, expect.any(String))
  expect(vi.mocked(notifyError).mock.calls[0]).toHaveLength(2)
})
