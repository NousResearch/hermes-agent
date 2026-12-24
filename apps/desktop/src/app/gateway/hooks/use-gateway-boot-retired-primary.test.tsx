import { act, cleanup, render } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $desktopBoot } from '@/store/boot'
import { $connectionsRegistry, _resetConnectionsForTests } from '@/store/connections'
import { $defaultProfileRoute } from '@/store/default-profile'
import { closeSecondaryGateways } from '@/store/gateway'
import { $activeGatewayProfile, $profiles } from '@/store/profile'
import { $connection, $gatewayState } from '@/store/session'
import { $sessionTiles } from '@/store/session-states'

import { FakeWebSocket } from '../../../test/fake-gateway-socket'

import { takeGatewaySurvivor } from './gateway-hmr-survivor'
import { useGatewayBoot } from './use-gateway-boot'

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
  mode: 'remote' as const,
  profile: 'default',
  token: 't',
  wsUrl: 'wss://vps.example.com/api/ws?token=t'
}

const coderConn = {
  authMode: 'token' as const,
  baseUrl: 'https://coder.example.com',
  connectionId: 'coder-remote',
  mode: 'remote' as const,
  profile: 'coder',
  token: 'c',
  wsUrl: 'wss://coder.example.com/api/ws?token=c'
}

function fakeDesktop() {
  const unsubscribe = () => () => undefined

  return {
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
    getConnection: vi.fn(async () => primaryConn),
    getGatewayWsUrl: vi.fn(async (conn?: { wsUrl?: string }) => conn?.wsUrl ?? primaryConn.wsUrl),
    onBackendExit: vi.fn(unsubscribe),
    onBootProgress: vi.fn(unsubscribe),
    onConnectionApplied: vi.fn(unsubscribe),
    onPowerResume: vi.fn(unsubscribe),
    onWindowStateChanged: vi.fn(unsubscribe),
    profile: { get: vi.fn(async () => ({ profile: 'default' })) },
    revalidateConnection: vi.fn(async () => ({ ok: true, rebuilt: false }))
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
  $profiles.set([])
  $sessionTiles.set([])
  _resetConnectionsForTests()
  $connectionsRegistry.set(null)
  $defaultProfileRoute.set(null)
  vi.useFakeTimers()
  FakeWebSocket.mode = 'open'
  FakeWebSocket.instances = []
  FakeWebSocket.pingMode = 'pong'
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
  $activeGatewayProfile.set('default')
  $connection.set(null)
  $profiles.set([])
  $sessionTiles.set([])
  _resetConnectionsForTests()
  $connectionsRegistry.set(null)
  $defaultProfileRoute.set(null)
  vi.useRealTimers()
  ;(globalThis as { WebSocket: unknown }).WebSocket = originalWebSocket
  delete (window as { hermesDesktop?: unknown }).hermesDesktop
})

async function flushAsync() {
  await act(async () => {
    await vi.advanceTimersByTimeAsync(0)
  })
}

async function advanceBackoff() {
  await act(async () => {
    await vi.advanceTimersByTimeAsync(15_000)
  })
}

describe('retired primary routing', () => {
  it('drops a tool-only registry primary and reconnects through the fallback main publishes', async () => {
    type Listener = (payload: {
      connectionId: string
      reason: 'removed' | 'saved' | 'tool-only' | 'updated'
    }) => void
    const listeners = new Set<Listener>()
    const sshPrimary = {
      ...primaryConn,
      connectionId: 'ssh-box',
      registryScoped: true,
      wsUrl: 'wss://ssh.example.com/api/ws?token=s'
    }
    const fallback = {
      ...coderConn,
      connectionId: 'local',
      mode: 'remote' as const,
      profile: 'default',
      registryScoped: true,
      wsUrl: 'ws://127.0.0.1:9191/api/ws?token=f'
    }
    let retired = false
    const desktop = {
      ...fakeDesktop(),
      getConnection: vi.fn(async () => (retired ? fallback : sshPrimary)),
      getConnectionFor: vi.fn(async () => fallback),
      getGatewayWsUrl: vi.fn(async (arg?: unknown) => {
        if (arg && typeof arg === 'object' && 'wsUrl' in arg) {
          return (arg as { wsUrl: string }).wsUrl
        }

        return retired ? fallback.wsUrl : sshPrimary.wsUrl
      }),
      getGatewayWsUrlFor: vi.fn(async () => (retired ? fallback.wsUrl : sshPrimary.wsUrl)),
      connections: {
        list: vi.fn(async () => ({
          version: 2,
          primary: retired ? 'local' : 'ssh-box',
          connections: [
            { id: 'ssh-box', kind: 'ssh', label: 'Box', ...(retired ? { agentToolsOnly: true } : {}) },
            { id: 'local', kind: 'local', label: 'This device' }
          ]
        })),
        setLastUsed: vi.fn(async () => ({ ok: true, registry: { version: 2, connections: [] } })),
        onChanged: (callback: Listener) => {
          listeners.add(callback)

          return () => listeners.delete(callback)
        }
      }
    }

    ;(window as { hermesDesktop?: unknown }).hermesDesktop = desktop
    render(<Harness />)
    await flushAsync()
    expect(FakeWebSocket.instances[0]?.url).toBe(sshPrimary.wsUrl)
    expect($connection.get()?.connectionId).toBe('ssh-box')

    retired = true
    await act(async () => {
      for (const callback of listeners) {
        callback({ connectionId: 'ssh-box', reason: 'tool-only' })
      }
    })
    await flushAsync()

    if (FakeWebSocket.instances.at(-1)?.url !== fallback.wsUrl) {
      await advanceBackoff()
    }

    expect(desktop.getConnection).toHaveBeenLastCalledWith(undefined, undefined)
    expect(desktop.getConnectionFor).not.toHaveBeenCalledWith(expect.objectContaining({ connectionId: 'ssh-box' }))
    expect(FakeWebSocket.instances.at(-1)?.url).toBe(fallback.wsUrl)
    expect($connection.get()?.connectionId).toBe('local')
  })
})
