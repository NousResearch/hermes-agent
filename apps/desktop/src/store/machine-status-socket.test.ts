// @vitest-environment jsdom
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { HermesGateway } from '@/api/client'

import { $fleetRoster, _resetFleetRosterForTests, refreshFleetRoster } from './fleet-roster'
import {
  closeSecondaryGateways,
  configureGatewayRegistry,
  openGatewayForAgent,
  pruneSecondaryGateways,
  SECONDARY_MIN_LIFETIME_MS,
  setPrimaryGateway,
  setPrimaryGatewayConnectionId
} from './gateway'
import { machineRowFactsNow, machineState } from './machine-status'

// A second saved gateway ("box") whose chat this window has open: the real gateway registry and
// JSON-RPC client, only the browser socket and Electron's descriptor lookup are simulated. The
// fleet roster was asked once, while box was up, and is not asked again on its own.
const boxUrl = 'wss://box.invalid/api/ws?profile=default'
const sockets: FakeSocket[] = []
let boxUp = true
// Whether the roster skips dialing box (`connect-on-demand`, as it does an SSH box it has not used).
let boxDeferred = false
// How long a new socket takes to open: a returning gateway's handshake is slow enough to watch.
let openDelayMs = 1
let primary: HermesGateway

class FakeSocket extends EventTarget {
  static readonly CONNECTING = 0
  static readonly OPEN = 1
  static readonly CLOSING = 2
  static readonly CLOSED = 3
  readyState = FakeSocket.CONNECTING

  constructor(readonly url: string) {
    super()
    sockets.push(this)
    setTimeout(() => {
      if (this.readyState === FakeSocket.CONNECTING) {
        this.readyState = FakeSocket.OPEN
        this.dispatchEvent(new Event('open'))
        this.receive({ jsonrpc: '2.0', method: 'event', params: { payload: {}, type: 'gateway.ready' } })
      }
    }, openDelayMs)
  }

  send(data: string): void {
    const { id } = JSON.parse(data) as { id: number }
    setTimeout(() => this.receive({ id, jsonrpc: '2.0', result: {} }), 1)
  }

  receive(frame: unknown): void {
    if (this.readyState === FakeSocket.OPEN) {
      this.dispatchEvent(new MessageEvent('message', { data: JSON.stringify(frame) }))
    }
  }

  close(): void {
    this.drop(1000)
  }

  drop(code = 1006): void {
    if (this.readyState !== FakeSocket.CLOSED) {
      this.readyState = FakeSocket.CLOSED
      this.dispatchEvent(new CloseEvent('close', { code, wasClean: code === 1000 }))
    }
  }
}

/** What box's row in the sidebar (and its popover, and Settings > Connections) reads. */
const boxState = () => machineState('box', false, 'open', $fleetRoster.get(), machineRowFactsNow('box'))

/** Ask the fleet roster (Electron's enumeration), which reports box as it is at that moment. */
async function askRoster(): Promise<void> {
  const asked = refreshFleetRoster({ force: true })
  await vi.advanceTimersByTimeAsync(1)
  await asked
}

async function openBox(): Promise<void> {
  const opened = openGatewayForAgent('box', 'default')
  await vi.advanceTimersByTimeAsync(10)
  await opened
}

beforeEach(async () => {
  vi.useFakeTimers()
  vi.spyOn(Math, 'random').mockReturnValue(0.5)
  vi.stubGlobal('WebSocket', FakeSocket)
  sockets.length = 0
  boxUp = true
  boxDeferred = false
  openDelayMs = 1
  ;(window as unknown as { hermesDesktop: unknown }).hermesDesktop = {
    getConnectionFor: vi.fn(async () => {
      // A stopped gateway refuses the descriptor/ticket step before any socket is made.
      if (!boxUp) {
        throw new Error('connect ECONNREFUSED 127.0.0.1:19480')
      }

      return {
        authMode: 'token',
        baseUrl: 'https://box.invalid',
        connectionId: 'box',
        mode: 'remote',
        profile: 'default',
        token: 't',
        wsUrl: boxUrl
      }
    }),
    getAgentRoster: vi.fn(async () => ({
      agents: [],
      sources: [
        boxDeferred
          ? { connectionId: 'box', error: 'connect-on-demand', kind: 'ssh', label: 'Box', reachable: true }
          : { connectionId: 'box', kind: 'remote', label: 'Box', reachable: boxUp }
      ]
    })),
    getGatewayWsUrlFor: vi.fn(async () => boxUrl)
  }
  configureGatewayRegistry({
    activeConnectionId: () => 'local',
    foregroundScopes: () => new Set(),
    onActiveRouteChanged: vi.fn(),
    onEvent: vi.fn()
  })
  primary = new HermesGateway()
  const connected = primary.connect('wss://local.invalid/api/ws')
  await vi.advanceTimersByTimeAsync(1)
  await connected
  setPrimaryGateway(primary, 'default')
  setPrimaryGatewayConnectionId('local')
  await askRoster()
})

afterEach(async () => {
  closeSecondaryGateways()
  // A roster asked after every socket settled leaves no socket's word behind for the next test.
  await vi.advanceTimersByTimeAsync(1)
  await askRoster()
  _resetFleetRosterForTests()
  primary.close()
  setPrimaryGateway(null)
  setPrimaryGatewayConnectionId(null)
  delete (window as unknown as { hermesDesktop?: unknown }).hermesDesktop
  vi.clearAllTimers()
  vi.useRealTimers()
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
})

it("a stopped gateway's machine reads down from its dropped socket, then connecting and up as it returns", async () => {
  await openBox()
  expect(boxState()).toBe('open')

  // Box stops: its socket drops and every redial is refused. The roster still says reachable.
  boxUp = false
  sockets.at(-1)!.drop()
  await vi.advanceTimersByTimeAsync(20_000)
  expect(boxState()).toBe('closed')

  // Box is back: the next scheduled redial dials a fresh socket (connecting), which then opens.
  boxUp = true
  openDelayMs = 2_000
  const before = sockets.length

  for (let tick = 0; tick < 200 && sockets.length === before; tick++) {
    await vi.advanceTimersByTimeAsync(100)
  }

  expect(boxState()).toBe('connecting')
  await vi.advanceTimersByTimeAsync(2_100)
  expect(boxState()).toBe('open')
})

it('a pruned socket to a stopped gateway keeps the machine down until the roster is asked again', async () => {
  await openBox()
  boxUp = false
  sockets.at(-1)!.drop()
  await vi.advanceTimersByTimeAsync(SECONDARY_MIN_LIFETIME_MS + 1_000)

  // Nothing holds box's socket any more: the pruner tears it down.
  pruneSecondaryGateways(new Set())
  expect(boxState()).toBe('closed')

  // Cancel a slow redial before it opens. The roster still says reachable, but the last socket dropped.
  boxUp = true
  openDelayMs = 5_000
  const redial = openGatewayForAgent('box', 'default').catch(() => undefined)
  await vi.advanceTimersByTimeAsync(50)
  expect(boxState()).toBe('connecting')
  boxUp = false
  closeSecondaryGateways()
  await vi.advanceTimersByTimeAsync(5_100)
  await redial
  expect(boxState()).toBe('closed')

  // A roster that deferred box did not ask it, so it says nothing newer than box's own socket.
  boxDeferred = true
  await askRoster()
  expect(boxState()).toBe('closed')

  // Asked again (and this time dialed), the roster is the newer word: down while box is, up once it is back.
  boxDeferred = false
  await askRoster()
  expect(boxState()).toBe('closed')
  boxUp = true
  await askRoster()
  expect(boxState()).toBe('open')
})
