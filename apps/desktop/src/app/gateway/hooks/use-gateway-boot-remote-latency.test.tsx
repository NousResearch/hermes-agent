import { act, cleanup, render } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { $desktopBoot } from '@/store/boot'
import { closeSecondaryGateways } from '@/store/gateway'
import { $activeGatewayProfile } from '@/store/profile'
import { $connection, $gatewayState } from '@/store/session'

import {
  RemoteLivenessTracker,
  type RemoteRevalidateOptions,
  revalidatePooledRemoteBackends
} from '../../../../electron/remote-liveness'
import { FakeWebSocket } from '../../../test/fake-gateway-socket'

import { takeGatewaySurvivor } from './gateway-hmr-survivor'
import { DEFERRED_CONFIG_REFRESH_MS } from './reconnect-gate'
import { useGatewayBoot } from './use-gateway-boot'

// Round trips a remote gateway costs Desktop: the REST reads that fill the
// sidebar and settings must not queue behind the WebSocket handshake.
vi.mock(import('@/store/terminal-backend-warning'), () => ({
  warnIfTerminalBackendUnavailable: vi.fn(async () => false)
}))

const HANDSHAKE_MS = 400
const originalWebSocket = globalThis.WebSocket

const remote = {
  authMode: 'token' as const,
  baseUrl: 'https://vps.example.com',
  connectionId: 'vps',
  mode: 'remote' as const,
  profile: 'default',
  token: 't',
  wsUrl: 'wss://vps.example.com/api/ws?token=t'
}

function closeGateways() {
  takeGatewaySurvivor()?.gateway.close()
  closeSecondaryGateways()
}

beforeEach(() => {
  closeGateways()
  $activeGatewayProfile.set('default')
  $connection.set(null)
  $gatewayState.set('idle')
  vi.useFakeTimers()
  FakeWebSocket.mode = 'open'
  FakeWebSocket.pingMode = 'pong'
  FakeWebSocket.instances = []
  FakeWebSocket.openDelayMs = HANDSHAKE_MS
  ;(globalThis as { WebSocket: unknown }).WebSocket = FakeWebSocket
  const off = () => () => undefined
  ;(window as { hermesDesktop?: unknown }).hermesDesktop = {
    getConnection: vi.fn(async () => remote),
    getGatewayWsUrl: vi.fn(async () => remote.wsUrl),
    getBootProgress: async () => ({ running: true, phase: 'init', progress: 0 }),
    onBootProgress: off,
    onBackendExit: off,
    onConnectionApplied: off,
    onPowerResume: off,
    onWindowStateChanged: off,
    revalidateConnection: vi.fn(async () => ({ ok: true, rebuilt: false })),
    profile: { get: async () => ({ profile: 'default' }), getDefault: async () => null }
  }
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
  closeGateways()
  $connection.set(null)
  FakeWebSocket.openDelayMs = 0
  FakeWebSocket.mode = 'open'
  FakeWebSocket.readyPayload = {}
  vi.useRealTimers()
  ;(globalThis as { WebSocket: unknown }).WebSocket = originalWebSocket
  delete (window as { hermesDesktop?: unknown }).hermesDesktop
})

function bootHarness() {
  const calls = { config: [] as boolean[], sessions: [] as boolean[] }
  const socketOpen = () => FakeWebSocket.instances.some(ws => ws.readyState === FakeWebSocket.OPEN)

  function Harness() {
    useGatewayBoot({
      beforeConnectionSwitch: () => undefined,
      handleGatewayEvent: () => undefined,
      handleServerRequest: () => false,
      onConnectionReady: () => undefined,
      onGatewayReady: () => undefined,
      refreshHermesConfig: async () => void calls.config.push(socketOpen()),
      refreshSessions: async () => void calls.sessions.push(socketOpen())
    })

    return null
  }

  render(<Harness />)

  return calls
}

it('boot starts the config and session-list reads during the WebSocket handshake, not after it', async () => {
  const calls = bootHarness()

  // Drain every await short of the handshake itself.
  await act(async () => {
    await vi.advanceTimersByTimeAsync(HANDSHAKE_MS - 1)
  })

  // Both REST reads are already in flight while the socket is still dialing.
  expect(calls).toEqual({ config: [false], sessions: [false] })
  expect($desktopBoot.get().running).toBe(true)

  await act(async () => {
    await vi.advanceTimersByTimeAsync(1)
  })

  expect($gatewayState.get()).toBe('open')
  expect($desktopBoot.get().running).toBe(false)
  // Still exactly one read each: nothing is refetched after the dial lands.
  expect(calls).toEqual({ config: [false], sessions: [false] })
})

it('a config read from a failed boot attempt cannot overwrite the retry that succeeded', async () => {
  FakeWebSocket.openDelayMs = 0
  FakeWebSocket.mode = 'fail'
  const reads: Array<() => void> = []
  const published: number[] = []

  function Harness() {
    useGatewayBoot({
      beforeConnectionSwitch: () => undefined,
      handleGatewayEvent: () => undefined,
      handleServerRequest: () => false,
      onConnectionReady: () => undefined,
      onGatewayReady: () => undefined,
      refreshHermesConfig: (_force, shouldPublish) =>
        new Promise<void>(resolve => {
          const attempt = reads.length
          reads.push(() => {
            if (shouldPublish?.() ?? true) {
              published.push(attempt)
            }

            resolve()
          })
        }),
      refreshSessions: async () => undefined
    })

    return null
  }

  render(<Harness />)
  await act(async () => {
    await vi.advanceTimersByTimeAsync(0)
  })
  // Attempt A's dial failed while its config read is still in flight.
  expect(reads).toHaveLength(1)

  FakeWebSocket.mode = 'open'
  await act(async () => {
    await vi.advanceTimersByTimeAsync(10_000)
  })
  expect(reads).toHaveLength(2)

  // Retry B's read lands first; A's slow one arrives after it.
  await act(async () => {
    reads[1]()
    reads[0]()
    await vi.advanceTimersByTimeAsync(0)
  })
  expect($desktopBoot.get().running).toBe(false)
  expect(published).toEqual([1])
})

async function bootThenDrop(code?: number) {
  const revalidate = (window as unknown as { hermesDesktop: { revalidateConnection: ReturnType<typeof vi.fn> } })
    .hermesDesktop.revalidateConnection

  FakeWebSocket.openDelayMs = 0
  bootHarness()
  await act(async () => {
    await vi.advanceTimersByTimeAsync(0)
  })
  expect($desktopBoot.get().running).toBe(false)
  revalidate.mockClear()

  await act(async () => {
    FakeWebSocket.instances.at(-1)?.drop(code)
    await vi.advanceTimersByTimeAsync(1_000)
  })
  expect($gatewayState.get()).toBe('open')

  return revalidate.mock.calls.length
}

it('a server-sent 1011 close redials without first re-probing the endpoint that just answered', async () => {
  expect(await bootThenDrop(1011)).toBe(0)
})

it('a link that died without a close frame is still re-probed before the redial', async () => {
  expect(await bootThenDrop()).toBe(1)
})

async function bootThenBlip(nextEpoch: string) {
  FakeWebSocket.openDelayMs = 0
  FakeWebSocket.readyPayload = { replay_epoch: 'proc-1' }
  const calls = bootHarness()

  await act(async () => {
    await vi.advanceTimersByTimeAsync(0)
  })
  expect($desktopBoot.get().running).toBe(false)
  expect([calls.config.length, calls.sessions.length]).toEqual([1, 1])

  // A sub-second blip: the socket drops and the backoff redials.
  FakeWebSocket.readyPayload = { replay_epoch: nextEpoch }
  await act(async () => {
    FakeWebSocket.instances.at(-1)?.drop()
    await vi.advanceTimersByTimeAsync(1_000)
  })
  expect($gatewayState.get()).toBe('open')
  expect(FakeWebSocket.instances).toHaveLength(2)

  configReadsAfterBoot = () => calls.config.length - 1

  return { config: calls.config.length - 1, sessions: calls.sessions.length - 1 }
}

let configReadsAfterBoot = () => 0

it('a reconnect to the same server process defers its config read past the redial, and still does it', async () => {
  // Session-list changes broadcast during the gap are not replayed, so that read stays.
  expect(await bootThenBlip('proc-1')).toEqual({ config: 0, sessions: 1 })

  // An edit made during the gap is not named by replay_epoch: the read still lands, once.
  await act(async () => {
    await vi.advanceTimersByTimeAsync(DEFERRED_CONFIG_REFRESH_MS)
  })
  expect(configReadsAfterBoot()).toBe(1)
})

it('a reconnect to a restarted server process re-reads its config', async () => {
  expect(await bootThenBlip('proc-2')).toEqual({ config: 1, sessions: 1 })
})

it('initial boot retry revalidates only the failing connectionId via revalidateGatewayDescriptor (#1)', async () => {
  const peerConn = { ...remote, connectionId: 'peer-b' }
  const revalidateConnection = vi.fn<(opts?: unknown) => Promise<{ ok: boolean; rebuilt: boolean }>>(async () => ({
    ok: true,
    rebuilt: true
  }))
  Object.assign(window.hermesDesktop as object, {
    getConnection: vi.fn(async () => peerConn),
    revalidateConnection
  })
  FakeWebSocket.mode = 'fail'
  FakeWebSocket.openDelayMs = 1

  bootHarness()

  await act(async () => {
    await vi.advanceTimersByTimeAsync(10_000)
  })

  expect(revalidateConnection).toHaveBeenCalled()
  expect(revalidateConnection.mock.calls[0]?.[0]).toMatchObject({ connectionId: 'peer-b', force: true })
})

it('initial boot retry bounds a hung revalidateConnection with a timeout and still retries (IeQCp)', async () => {
  const peerConn = { ...remote, connectionId: 'peer-hang' }
  const getConnection = vi.fn(async () => peerConn)
  const revalidateConnection = vi.fn(() => new Promise<{ ok: boolean; rebuilt: boolean }>(() => {}))
  Object.assign(window.hermesDesktop as object, { getConnection, revalidateConnection })
  FakeWebSocket.mode = 'fail'
  FakeWebSocket.openDelayMs = 1

  bootHarness()

  await act(async () => {
    await vi.advanceTimersByTimeAsync(25_000)
  })

  expect(revalidateConnection).toHaveBeenCalled()
  expect(getConnection.mock.calls.length).toBeGreaterThanOrEqual(2)
})

it.each([
  { alive: true, kept: true, name: 'keeps a healthy SSH tunnel another window is using' },
  { alive: false, kept: false, name: 'retires an SSH tunnel that stays dead' }
])('initial boot retry $name', async ({ alive, kept }) => {
  const sshConn = { ...remote, baseUrl: 'http://127.0.0.1:4100', connectionId: 'ssh-a', remoteKind: 'ssh' as const }
  const pool = new Map([
    ['conn:ssh-a::default', { connectionPromise: Promise.resolve(sshConn), remoteBaseUrl: sshConn.baseUrl }]
  ])
  const probe = vi.fn(async () => {
    if (!alive) {
      throw new Error('ECONNREFUSED')
    }
  })
  const tracker = new RemoteLivenessTracker()

  // Main's side of the call, over the pool every window shares.
  Object.assign(window.hermesDesktop as object, {
    getConnection: vi.fn(async () => sshConn),
    revalidateConnection: async (opts?: RemoteRevalidateOptions) => {
      const { dropped } = await revalidatePooledRemoteBackends({
        entries: pool.entries(),
        force: opts?.force,
        log: () => undefined,
        probe,
        stopBackend: key => void pool.delete(key),
        tracker
      })

      return { ok: true, rebuilt: dropped.length > 0 }
    }
  })
  FakeWebSocket.mode = 'fail'
  FakeWebSocket.openDelayMs = 1

  bootHarness()

  await act(async () => {
    await vi.advanceTimersByTimeAsync(30_000)
  })

  expect(pool.has('conn:ssh-a::default')).toBe(kept)
})
