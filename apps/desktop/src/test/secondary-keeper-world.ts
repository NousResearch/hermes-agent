/**
 * Test world for the secondary keeper tests: the real renderer gateway store and the real window
 * keeper, with only the Electron bridge (`window.hermesDesktop`) and the WebSocket class simulated.
 * No ssh, no network, no main process. Fake timers and a fixed Math.random make the full-jitter
 * redial ladder deterministic. Every dial here fails instantly, so counts are lower bounds on
 * what real (slow) dials would give in the same time.
 */
import { vi } from 'vitest'

import { HermesGateway } from '@/api/client'
import type { DesktopConnectionsRegistry } from '@/global'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { $fleetRoster } from '@/store/fleet-roster'
import {
  closeSecondaryGateways,
  configureGatewayRegistry,
  setPrimaryGateway,
  setPrimaryGatewayConnectionId
} from '@/store/gateway'
import { $primaryGatewayRoute } from '@/store/gateway-primary-route'

export const PRIMARY = 'root-3'
export const JOHN = 'john-2'
export const OTHER = 'ops-4'
export const OK_URL = 'wss://ok.invalid/api/ws'
export const SESSION_ID = 'keeper-turn-session'

export type Dial = { at: number; id: string; profile: string }
export type Answer = 'fail' | 'ok'

export interface SequencedEvent {
  payload: Record<string, unknown>
  seq: number
  session_id: string
  type: string
}

export class NetworkSocket extends EventTarget {
  static readonly CONNECTING = 0
  static readonly OPEN = 1
  static readonly CLOSING = 2
  static readonly CLOSED = 3
  static all: NetworkSocket[] = []
  static history: SequencedEvent[] = []
  readyState = NetworkSocket.CONNECTING

  constructor(readonly url: string) {
    super()
    NetworkSocket.all.push(this)
    setTimeout(() => {
      if (this.readyState !== NetworkSocket.CONNECTING) {
        return
      }

      this.readyState = NetworkSocket.OPEN
      this.dispatchEvent(new Event('open'))
      this.receive({ jsonrpc: '2.0', method: 'event', params: { type: 'gateway.ready', payload: {} } })
    }, 1)
  }

  send(data: string): void {
    const request = JSON.parse(data) as { id: number; method: string; params: Record<string, unknown> }

    const result =
      request.method === 'session.events.since'
        ? {
            events: NetworkSocket.history.filter(
              event => event.session_id === request.params.session_id && event.seq > Number(request.params.last_seen)
            )
          }
        : request.method === 'prompt.submit'
          ? { status: 'streaming' }
          : {}

    setTimeout(() => this.receive({ jsonrpc: '2.0', id: request.id, result }), 1)
  }

  receive(frame: unknown): void {
    if (this.readyState === NetworkSocket.OPEN) {
      this.dispatchEvent(new MessageEvent('message', { data: JSON.stringify(frame) }))
    }
  }

  close(): void {
    this.readyState = NetworkSocket.CLOSED
    this.dispatchEvent(new CloseEvent('close', { code: 1000, wasClean: true }))
  }

  networkDrop(): void {
    this.readyState = NetworkSocket.CLOSED
    this.dispatchEvent(new CloseEvent('close', { code: 1006, wasClean: false }))
  }
}

export interface KeeperWorld {
  /** Per connection: what the main process answers to the next dial. Absent = fail fast. */
  answers: Record<string, () => Answer>
  dials: Dial[]
  onEvent: ReturnType<typeof vi.fn>
  primary: HermesGateway
  /** Deliver a gateway event to every open mock socket, with a sequence number for replay. */
  publish: (type: string, payload?: Record<string, unknown>) => void
  sockets: () => NetworkSocket[]
}

export const registryOf = (ids: string[]): DesktopConnectionsRegistry =>
  ({
    connections: ids.map(id => ({ id, kind: 'ssh', label: id, tokenPreview: null, tokenSet: false })),
    primary: PRIMARY,
    secureTokenStorage: true,
    version: 2
  }) as unknown as DesktopConnectionsRegistry

/** The text the main process throws when a login cannot run Hermes: an instant, non-timeout refusal. */
export const fastFailure = () =>
  new Error('The Hermes path you set is not an executable on the remote host: "/root/.local/bin/hermes".')

export const START = Date.parse('2026-12-21T09:00:00Z')

export async function setupKeeperWorld(): Promise<KeeperWorld> {
  vi.useFakeTimers()
  vi.setSystemTime(new Date(START))
  vi.spyOn(Math, 'random').mockReturnValue(0.5)
  vi.spyOn(console, 'error').mockImplementation(() => undefined)
  vi.spyOn(console, 'warn').mockImplementation(() => undefined)
  vi.stubGlobal('WebSocket', NetworkSocket)
  NetworkSocket.all = []
  NetworkSocket.history = []

  const onEvent = vi.fn()

  const world: KeeperWorld = {
    answers: {},
    dials: [],
    onEvent,
    primary: new HermesGateway(),
    publish: (type, payload = {}) => {
      const event: SequencedEvent = {
        payload,
        seq: NetworkSocket.history.length + 1,
        session_id: SESSION_ID,
        type
      }

      NetworkSocket.history.push(event)
      NetworkSocket.all
        .filter(socket => socket.url === OK_URL)
        .forEach(socket => socket.receive({ jsonrpc: '2.0', method: 'event', params: event }))
    },
    sockets: () => NetworkSocket.all.filter(socket => socket.url === OK_URL)
  }

  configureGatewayRegistry({
    activeConnectionId: () => PRIMARY,
    foregroundScopes: () => new Set(),
    onEvent,
    onActiveRouteChanged: () => undefined
  })
  ;(window as unknown as { hermesDesktop: unknown }).hermesDesktop = {
    getConnectionFor: vi.fn(async ({ connectionId, profile }: { connectionId: string; profile: string }) => {
      world.dials.push({ at: Date.now(), id: connectionId, profile })

      if ((world.answers[connectionId]?.() ?? 'fail') === 'fail') {
        throw fastFailure()
      }

      return {
        authMode: 'token',
        baseUrl: 'https://ok.invalid',
        connectionId,
        mode: 'remote',
        profile,
        token: 'test-only',
        wsUrl: OK_URL
      }
    }),
    getGatewayWsUrlFor: vi.fn(async () => OK_URL)
  }

  const connected = world.primary.connect('wss://primary.invalid/api/ws')
  await vi.advanceTimersByTimeAsync(2)
  await connected
  setPrimaryGateway(world.primary, 'default')
  setPrimaryGatewayConnectionId(PRIMARY)
  $connectionsRegistry.set(registryOf([PRIMARY, JOHN]))
  $primaryGatewayRoute.set({ connectionId: PRIMARY, mode: 'remote' })
  $fleetRoster.set(null)

  return world
}

export function teardownKeeperWorld(world: KeeperWorld | undefined): void {
  closeSecondaryGateways()
  world?.primary.close()
  setPrimaryGateway(null)
  setPrimaryGatewayConnectionId(null)
  delete (window as unknown as { hermesDesktop?: unknown }).hermesDesktop
  vi.clearAllTimers()
  vi.useRealTimers()
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
}

export const dialsFor = (world: KeeperWorld, id: string, profile = 'default') =>
  world.dials.filter(dial => dial.id === id && dial.profile === profile)

export const gapsOf = (list: Dial[]) => list.slice(1).map((dial, index) => dial.at - list[index].at)

/** Seconds since the start of the scenario, for compact assertions and logs. */
export const secondsSince = (at: number) => Math.round((at - START) / 1000)
