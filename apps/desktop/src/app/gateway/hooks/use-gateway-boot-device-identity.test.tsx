import { userDeviceAgentKey } from '@hermes/shared'
import { act, cleanup, render } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { HermesGateway } from '@/api/client'
import {
  closeSecondaryGateways,
  ensureGatewayForAgent,
  type ScopedServerRequest,
  setPrimaryGatewayConnection
} from '@/store/gateway'
import { $activeGatewayProfile } from '@/store/profile'
import { $connection, $gatewayState } from '@/store/session'
import { runtimeSessionOwner } from '@/store/session-states'

import { takeGatewaySurvivor } from './gateway-hmr-survivor'
import { useGatewayBoot } from './use-gateway-boot'

vi.mock(import('@/store/notifications'), async importOriginal => ({
  ...(await importOriginal()),
  notifyError: vi.fn()
}))

vi.mock(import('@/store/terminal-backend-warning'), () => ({
  warnIfTerminalBackendUnavailable: vi.fn(async () => false)
}))

/** A backend that offers the device bridge: answers `client.capabilities` and pings, records every frame. */
class DeviceBackendSocket extends EventTarget {
  static OPEN = 1
  static CLOSED = 3
  static instances: DeviceBackendSocket[] = []

  readyState = 0
  sent: Array<{ id?: string; method?: string; params?: Record<string, unknown> }> = []

  constructor(readonly url: string) {
    super()
    DeviceBackendSocket.instances.push(this)
    queueMicrotask(() => {
      this.readyState = DeviceBackendSocket.OPEN
      this.dispatchEvent(new Event('open'))
      this.frame({ jsonrpc: '2.0', method: 'event', params: { payload: {}, type: 'gateway.ready' } })
    })
  }

  send(data: string) {
    const frame = JSON.parse(data) as { id?: string; method?: string; params?: Record<string, unknown> }

    this.sent.push(frame)

    if (frame.method === 'client.capabilities') {
      queueMicrotask(() =>
        this.frame({
          id: frame.id,
          jsonrpc: '2.0',
          result: {
            device_bridge: true,
            device_bridge_connections: true,
            device_bridge_profiles: true,
            server_requests: []
          }
        })
      )
    } else if (frame.method === 'ping' || frame.method === 'gateway.ping') {
      queueMicrotask(() => this.frame({ id: frame.id, jsonrpc: '2.0', result: { pong: true } }))
    }
  }

  frame(payload: unknown) {
    this.dispatchEvent(new MessageEvent('message', { data: JSON.stringify(payload) }))
  }

  close() {
    this.readyState = DeviceBackendSocket.CLOSED
    this.dispatchEvent(new CloseEvent('close'))
  }

  declarations() {
    return this.sent.filter(frame => frame.params && 'device' in frame.params).map(frame => frame.params!.device)
  }
}

const descriptor = {
  arch: 'x64',
  cwd: '/home/me',
  device_id: 'dev-1',
  home: '/home/me',
  hostname: 'pc',
  os: 'linux' as const,
  os_version: 'Linux',
  shell: '/bin/bash',
  shell_available: true,
  temp_dir: '/tmp',
  username: 'me'
}

const tower = {
  authMode: 'token' as const,
  baseUrl: 'https://tower.example.com',
  connectionId: 'tower',
  mode: 'remote' as const,
  profile: 'default',
  token: 't',
  wsUrl: 'wss://tower.example.com/api/ws?token=t'
}

const spark = {
  ...tower,
  baseUrl: 'https://spark.example.com',
  connectionId: 'spark',
  wsUrl: 'wss://spark.example.com/api/ws'
}

async function flushAsync() {
  for (let i = 0; i < 8; i += 1) {
    await act(async () => {
      await vi.advanceTimersByTimeAsync(0)
    })
  }
}

describe('the primary socket speaks for the connection it was dialed for', () => {
  const realWs = globalThis.WebSocket
  const requests: ScopedServerRequest[] = []
  let primary: HermesGateway | null = null

  function Harness() {
    useGatewayBoot({
      beforeConnectionSwitch: () => undefined,
      handleGatewayEvent: () => undefined,
      handleServerRequest: request => {
        requests.push(request)

        return false
      },
      onConnectionReady: () => undefined,
      onGatewayReady: gateway => void (primary = gateway),
      refreshHermesConfig: async () => undefined,
      refreshSessions: async () => undefined
    })

    return null
  }

  beforeEach(() => {
    takeGatewaySurvivor()?.gateway.close()
    closeSecondaryGateways()
    vi.useFakeTimers()
    DeviceBackendSocket.instances = []
    requests.length = 0
    globalThis.WebSocket = DeviceBackendSocket as unknown as typeof WebSocket
    $activeGatewayProfile.set('default')
    $connection.set(null)
    $gatewayState.set('idle')
    ;(window as { hermesDesktop?: unknown }).hermesDesktop = {
      getBootProgress: vi.fn(async () => ({ error: null, message: '', phase: 'init', progress: 0, running: true })),
      getConnection: vi.fn(async () => tower),
      getConnectionFor: vi.fn(async () => ({ ...spark, profile: 'work', sharedPrimary: true })),
      getGatewayWsUrl: vi.fn(async (conn?: { wsUrl?: string }) => conn?.wsUrl ?? tower.wsUrl),
      onBackendExit: vi.fn(() => () => undefined),
      onBootProgress: vi.fn(() => () => undefined),
      onConnectionApplied: vi.fn(() => () => undefined),
      profile: { get: vi.fn(async () => ({ profile: 'default' })) },
      // Spark's default agent is Off; tower's is on the default (Ask).
      userDevice: {
        onChanged: () => () => undefined,
        state: async () => ({
          agents: { [userDeviceAgentKey({ connectionId: 'spark', profile: 'default' })]: 'off' },
          descriptor
        })
      }
    }
  })

  afterEach(() => {
    cleanup()
    takeGatewaySurvivor()?.gateway.close()
    closeSecondaryGateways()
    delete (window as { hermesDesktop?: unknown }).hermesDesktop
    globalThis.WebSocket = realWs
    vi.useRealTimers()
  })

  it("keeps tower's identity on declarations, requests and events while Spark is in front", async () => {
    render(<Harness />)
    await flushAsync()

    const socket = DeviceBackendSocket.instances[0]!

    expect($gatewayState.get()).toBe('open')
    expect(socket.declarations()).toEqual([expect.objectContaining({ device_id: 'dev-1', off_profiles: [] })])

    await expect(ensureGatewayForAgent('spark', 'work')).resolves.toBe(true)
    expect($activeGatewayProfile.get()).toBe('work')
    primary!.redeclareDevice()
    await flushAsync()

    expect(socket.declarations().at(-1)).toMatchObject({ off_profiles: [] })

    act(() =>
      socket.frame({
        id: 'srq-1',
        jsonrpc: '2.0',
        method: 'device.authorize',
        params: { device_id: 'dev-1', profile: 'default', session_id: 's1', summary: 'ls', tool: 'terminal' }
      })
    )

    const owner = { connectionId: 'tower', profile: 'default' }
    expect.soft(requests).toMatchObject([owner])

    const emit = (sessionId: string) =>
      socket.frame({ jsonrpc: '2.0', method: 'event', params: { type: 'session.info', session_id: sessionId } })

    emit('tower-chat')
    expect.soft(runtimeSessionOwner('tower-chat')).toEqual(owner)

    // An unnamed primary inherits neither Spark's id nor its shared-profile marker.
    setPrimaryGatewayConnection({ mode: 'remote' })
    emit('unnamed-chat')
    expect(runtimeSessionOwner('unnamed-chat')).toBeUndefined()
  })

  it('declares for the connection the primary was last pointed at, whichever boot effect recorded it', async () => {
    render(<Harness />)
    await flushAsync()

    const socket = DeviceBackendSocket.instances[0]!

    // A hot reload's new boot effect adopts this gateway and records the primary moving to spark: the
    // gateway's own dial target follows, never the identity the effect that built it captured.
    setPrimaryGatewayConnection(spark)
    primary!.redeclareDevice()
    await flushAsync()

    expect(socket.declarations().at(-1)).toMatchObject({ connection_id: 'spark', off_profiles: ['default'] })
  })
})
