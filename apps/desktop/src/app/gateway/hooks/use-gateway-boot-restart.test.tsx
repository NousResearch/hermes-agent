import { act, cleanup, render } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $desktopBoot } from '@/store/boot'
import { closeSecondaryGateways } from '@/store/gateway'
import { $activeGatewayProfile, $profiles, ensureGatewayAgent } from '@/store/profile'
import {
  $awaitingResponse,
  $busy,
  $connection,
  $currentModel,
  $gatewayState,
  getComposerModelSelection,
  getNewChatModelSelection,
  getRememberedWorkspaceCwd,
  markComposerSelectionManual,
  setCurrentCwd,
  setCurrentModel
} from '@/store/session'
import { clearAllSessionStates } from '@/store/session-states'

import { takeGatewaySurvivor } from './gateway-hmr-survivor'
import { useGatewayBoot } from './use-gateway-boot'

vi.mock(import('@/store/notifications'), async importOriginal => ({
  ...(await importOriginal()),
  notifyError: vi.fn()
}))

vi.mock(import('@/store/terminal-backend-warning'), () => ({
  warnIfTerminalBackendUnavailable: vi.fn(async () => false)
}))

class FakeWebSocket extends EventTarget {
  static OPEN = 1
  static CLOSED = 3
  static instances: FakeWebSocket[] = []

  readyState = 0
  url: string

  constructor(url: string) {
    super()
    this.url = url
    FakeWebSocket.instances.push(this)
    queueMicrotask(() => {
      if (this.readyState !== 0) {
        return
      }

      this.readyState = FakeWebSocket.OPEN
      this.dispatchEvent(new Event('open'))
    })
  }

  send(data: string) {
    const frame = JSON.parse(data) as { id?: string; method?: string }

    if (frame.method === 'gateway.hello' && frame.id) {
      queueMicrotask(() => {
        if (this.readyState !== FakeWebSocket.OPEN) {
          return
        }

        this.dispatchEvent(
          new MessageEvent('message', {
            data: JSON.stringify({
              jsonrpc: '2.0',
              id: frame.id,
              result: { protocol_version: 2, server_version: 'test' }
            })
          })
        )
      })
    }
  }

  close(code = 1000, reason = '') {
    if (this.readyState === FakeWebSocket.CLOSED) {
      return
    }

    this.readyState = FakeWebSocket.CLOSED
    this.dispatchEvent(new CloseEvent('close', { code, reason }))
  }

  drop(code = 1006, reason = '') {
    this.close(code, reason)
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

async function flushAsync() {
  for (let i = 0; i < 6; i += 1) {
    await act(async () => {
      await vi.advanceTimersByTimeAsync(0)
    })
  }
}

async function advanceBackoff() {
  await act(async () => {
    await vi.advanceTimersByTimeAsync(2500)
  })
  await flushAsync()
}

describe('local canonical gateway restart reconnect (#162473)', () => {
  const realWs = globalThis.WebSocket

  beforeEach(() => {
    const leftover = takeGatewaySurvivor()

    if (leftover) {
      try {
        leftover.gateway.close()
      } catch {
        // ignore
      }
    }

    closeSecondaryGateways()
    vi.useFakeTimers()
    FakeWebSocket.instances = []
    globalThis.WebSocket = FakeWebSocket as unknown as typeof WebSocket
    $activeGatewayProfile.set('default')
    $connection.set(null)
    $profiles.set([])
    $gatewayState.set('idle')
    $busy.set(false)
    $awaitingResponse.set(false)
    clearAllSessionStates()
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
    const survivor = takeGatewaySurvivor()

    if (survivor) {
      try {
        survivor.gateway.close()
      } catch {
        // ignore
      }
    }

    closeSecondaryGateways()
    delete (window as { hermesDesktop?: unknown }).hermesDesktop
    globalThis.WebSocket = realWs
    vi.useRealTimers()
  })

  it('recovers onto a new loopback port after a 1013 close and transient unminted-ticket fallback', async () => {
    const port1Conn = {
      authMode: 'native' as const,
      baseUrl: 'http://127.0.0.1:42001',
      connectionId: 'local',
      mode: 'local' as const,
      profile: 'default',
      token: '',
      wsUrl: 'ws://127.0.0.1:42001/api/ws?native_dial=unminted'
    }
    const port2Conn = {
      ...port1Conn,
      baseUrl: 'http://127.0.0.1:42002',
      wsUrl: 'ws://127.0.0.1:42002/api/ws?native_dial=unminted'
    }

    let currentConn = port1Conn
    let mintAttempt = 0

    ;(window as { hermesDesktop?: unknown }).hermesDesktop = {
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
      getConnection: vi.fn(async () => currentConn),
      getGatewayWsUrl: vi.fn(async () => {
        mintAttempt += 1

        if (mintAttempt === 1) {
          return { ok: true as const, wsUrl: 'ws://127.0.0.1:42001/api/ws?native_dial=dial-1&ticket=t1' }
        }

        if (mintAttempt === 2) {
          // Gateway is mid-systemd-restart: mint refuses, so resolveGatewayWsUrl falls back to
          // `native_dial=unminted` and openGatewaySocket throws synchronously.
          return {
            error: 'Gateway inaccessible (service_identity_unverified).',
            ok: false as const
          }
        }

        // Next backoff attempt: main re-ensured the new gateway on port 42002.
        currentConn = port2Conn

        return { ok: true as const, wsUrl: 'ws://127.0.0.1:42002/api/ws?native_dial=dial-2&ticket=t2' }
      }),
      onBackendExit: vi.fn(() => () => {}),
      onBootProgress: vi.fn(() => () => {}),
      onConnectionApplied: vi.fn(() => () => {})
    }

    render(<Harness />)
    await flushAsync()

    expect($gatewayState.get()).toBe('open')
    expect($connection.get()?.baseUrl).toBe('http://127.0.0.1:42001')
    expect(FakeWebSocket.instances).toHaveLength(1)
    expect(FakeWebSocket.instances[0]!.url).toContain('127.0.0.1:42001')

    // Clean systemd restart closes the WS with code 1013.
    act(() => FakeWebSocket.instances[0]!.drop(1013))
    expect($gatewayState.get()).toBe('closed')

    // First reconnect attempt hits the mid-restart mint failure (unminted fallback throws synchronously).
    await advanceBackoff()
    expect($gatewayState.get()).not.toBe('connecting')

    // Second reconnect attempt mints against the new gateway port 42002 and reattaches.
    await advanceBackoff()
    expect(FakeWebSocket.instances).toHaveLength(2)
    expect(FakeWebSocket.instances[1]!.url).toContain('127.0.0.1:42002')
    expect($gatewayState.get()).toBe('open')
    expect($connection.get()?.baseUrl).toBe('http://127.0.0.1:42002')
  })

  it.each(['default', 'work'])('a reconnect leaves the composer and project folder with "%s"', async agent => {
    const host = {
      authMode: 'native' as const,
      baseUrl: 'http://127.0.0.1:42001',
      connectionId: 'local',
      mode: 'local' as const,
      profile: 'default',
      token: '',
      wsUrl: 'ws://127.0.0.1:42001/api/ws?native_dial=dial-1&ticket=t1'
    }

    const getConnection = async (profile?: string) =>
      profile === 'work' ? { ...host, profile, sharedPrimary: true } : host

    ;(window as { hermesDesktop?: unknown }).hermesDesktop = {
      getBootProgress: async () => $desktopBoot.get(),
      getConnection,
      getConnectionFor: async (route: { profile: string }) => ({
        ...(await getConnection(route.profile)),
        registryScoped: true
      }),
      getGatewayWsUrl: async () => ({ ok: true, wsUrl: host.wsUrl }),
      onBackendExit: () => () => {},
      onBootProgress: () => () => {},
      onConnectionApplied: () => () => {}
    }

    const pick = (model: string) => {
      setCurrentModel(model)
      markComposerSelectionManual()
    }

    const other = agent === 'work' ? 'default' : 'work'
    render(<Harness />)
    await flushAsync()
    expect($gatewayState.get()).toBe('open')

    for (const profile of [other, agent]) {
      const activated = ensureGatewayAgent('local', profile)
      await flushAsync()
      await activated
      pick(`${profile}-pick`)
      setCurrentCwd(`/${profile}`)
    }

    // Another window saves a newer pick for this agent under the open draft.
    const key = `hermes.desktop.composer.model${agent === 'work' ? '.registry.local.work' : ''}`
    window.localStorage.setItem(key, 'newer')
    act(() => FakeWebSocket.instances.at(-1)!.drop())
    await advanceBackoff()

    expect(FakeWebSocket.instances).toHaveLength(2)
    expect($currentModel.get()).toBe(`${agent}-pick`)
    expect(getNewChatModelSelection().model).toBe(`${agent}-pick`)
    expect(getRememberedWorkspaceCwd()).toBe(`/${agent}`)

    pick('after')
    expect(window.localStorage.getItem(key)).toBe('after')
    expect(getComposerModelSelection(`.registry.local.${other}`).model).toBe(`${other}-pick`)
  })
})
