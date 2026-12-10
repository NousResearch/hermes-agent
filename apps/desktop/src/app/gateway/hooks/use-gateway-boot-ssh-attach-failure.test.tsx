import { act, cleanup, render } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { $desktopBoot } from '@/store/boot'
import { closeSecondaryGateways } from '@/store/gateway'
import { notifyError, readableError } from '@/store/notifications'
import { $activeGatewayProfile } from '@/store/profile'
import { $connection, $gatewayState } from '@/store/session'

import { sshGatewayAttachIpcError } from '../../../../../shared/src/ssh-gateway-attach-errors'
import { FakeWebSocket } from '../../../test/fake-gateway-socket'

import { takeGatewaySurvivor } from './gateway-hmr-survivor'
import { useGatewayBoot } from './use-gateway-boot'

// An SSH gateway attach failure as the renderer really receives it: main rejects the
// hermes:connection invoke() and Electron hands back a fresh Error with only the message.
// Startup (boot) and a Settings connection change (softSwitch) must both keep the kind and
// show the gateway's whole reason with the --no-ssh-gateway-attach way out.

vi.mock(import('@/store/notifications'), async importOriginal => ({
  ...(await importOriginal()),
  notifyError: vi.fn()
}))

vi.mock(import('@/store/terminal-backend-warning'), () => ({
  warnIfTerminalBackendUnavailable: vi.fn(async () => false)
}))

const primaryConn = {
  authMode: 'token' as const,
  baseUrl: 'https://vps.example.com',
  connectionId: 'primary-vps',
  profile: 'default',
  token: 't',
  wsUrl: 'wss://vps.example.com/api/ws?token=t'
}

// What ssh-gateway-attach.ts throws for an indeterminate probe (its own tests pin the text).
const ATTACH_REASON =
  'Could not tell whether Hermes on this host can attach Desktop to its gateway (the probe was killed (exit 137)). Desktop did not start a private session instead. Check the SSH connection and retry.\nTo connect without the host gateway, launch Desktop with --no-ssh-gateway-attach.'

const attachRejection = () =>
  new Error(
    `Error invoking remote method 'hermes:connection': ${String(
      sshGatewayAttachIpcError(Object.assign(new Error(ATTACH_REASON), { kind: 'gateway-probe-indeterminate' }))
    )}`
  )

let connectionApplied: null | (() => void) = null

function fakeDesktop() {
  const unsubscribe = () => () => undefined

  return {
    getConnection: vi.fn(async (): Promise<typeof primaryConn> => primaryConn),
    getGatewayWsUrl: vi.fn(async (conn?: { wsUrl?: string }) => conn?.wsUrl ?? primaryConn.wsUrl),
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

it('boot(): an SSH gateway attach failure across invoke() keeps its kind and reason, and a later failure drops the kind', async () => {
  const desktop = fakeDesktop()
  desktop.getConnection.mockImplementation(async () => {
    throw attachRejection()
  })
  ;(window as { hermesDesktop?: unknown }).hermesDesktop = desktop

  render(<Harness />)
  await flushAsync()

  expect($desktopBoot.get()).toMatchObject({ error: ATTACH_REASON, errorKind: 'gateway-probe-indeterminate' })
  expect(readableError(vi.mocked(notifyError).mock.calls[0][0], 'fallback').message).toBe(ATTACH_REASON)

  const later = new Error('Hermes backend did not become ready: timeout')
  desktop.getConnection.mockImplementation(async () => {
    throw later
  })
  await act(async () => {
    connectionApplied?.()
    await vi.advanceTimersByTimeAsync(0)
  })

  expect($desktopBoot.get().error).toBe(later.message)
  expect($desktopBoot.get().errorKind ?? null).toBeNull()
})

it('softSwitch(): a Settings switch whose SSH gateway attach fails across invoke() shows the whole reason', async () => {
  const desktop = fakeDesktop()
  ;(window as { hermesDesktop?: unknown }).hermesDesktop = desktop

  render(<Harness />)
  await flushAsync()
  expect($gatewayState.get()).toBe('open')

  desktop.getConnection.mockImplementationOnce(async () => {
    throw attachRejection()
  })
  await act(async () => {
    connectionApplied?.()
    await vi.advanceTimersByTimeAsync(0)
  })

  expect(notifyError).toHaveBeenCalledTimes(1)
  expect(ATTACH_REASON.length).toBeGreaterThan(180)
  expect(readableError(vi.mocked(notifyError).mock.calls[0][0], 'fallback')).toEqual({
    message: ATTACH_REASON,
    category: 'other'
  })
  expect($desktopBoot.get()).toMatchObject({ error: ATTACH_REASON, errorKind: 'gateway-probe-indeterminate' })
})
