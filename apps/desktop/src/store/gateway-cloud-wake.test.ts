// @vitest-environment jsdom
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

// The user's own open of a connection carries `wake` to its dial (the Webapp reaches a Cloud machine
// first on it, so a sleeping one wakes and a refused Nous login says so); nothing else does. These
// pin the two doors a user's open can take: an activation, and joining a dial already in flight.

vi.mock('@/hermes', () => ({
  HermesGateway: class {
    connectionState = 'closed'
    connect = vi.fn(async () => {
      this.connectionState = 'open'
    })
    request = vi.fn(async () => ({}))
    close = vi.fn()
    onEvent = vi.fn(() => () => {})
    onState = vi.fn(() => () => {})
  },
  setApiRequestConnection: vi.fn()
}))
vi.mock('@/store/session', () => ({ setConnection: vi.fn(), setGatewayState: vi.fn() }))
vi.mock('@/store/notify-baseline', () => ({ markNativeNotifyBaseline: vi.fn() }))

const { closeSecondaryGateways, configureGatewayRegistry, ensureGatewayForAgent, openGatewayForAgent, setPrimaryGateway } =
  await import('./gateway')

interface Dial {
  connectionId: string
  profile: string
  wake?: boolean
}

let dials: Dial[]
let answerDial: (dial: Dial) => Promise<unknown>

beforeEach(() => {
  dials = []
  answerDial = async ({ profile }) => ({ port: 6161, profile, token: 'registry-token' })
  configureGatewayRegistry({ onEvent: vi.fn() })
  closeSecondaryGateways()
  ;(window as unknown as { hermesDesktop: unknown }).hermesDesktop = {
    getConnection: vi.fn(async () => ({ port: 4242, token: 'primary-token' })),
    getConnectionFor: vi.fn(async (dial: Dial) => {
      dials.push(dial)

      return answerDial(dial)
    }),
    getGatewayWsUrlFor: vi.fn(async () => 'ws://127.0.0.1:6161/ws')
  }
  setPrimaryGateway({ connectionState: 'open', request: vi.fn(async () => ({})) } as never, 'default')
})

afterEach(() => {
  closeSecondaryGateways()
  vi.clearAllMocks()
  delete (window as unknown as { hermesDesktop?: unknown }).hermesDesktop
})

it('an activation (rail switch, session resume) is the user’s open: its dial may wake the machine', async () => {
  await expect(ensureGatewayForAgent('owl', 'default')).resolves.toBe(true)
  expect(dials.at(-1)).toMatchObject({ connectionId: 'owl', wake: true })
})

it('a user’s open that joins a failing reconnect dial is redone as the user’s own, with wake', async () => {
  let failReconnect: (error: Error) => void = () => undefined

  answerDial = () =>
    new Promise((_resolve, reject) => {
      failReconnect = reject
    })

  const reconnect = openGatewayForAgent('owl', 'default').catch(() => undefined)
  await vi.waitFor(() => expect(dials).toHaveLength(1))
  expect(dials[0].wake).toBeUndefined()

  answerDial = async ({ profile }) => ({ port: 6161, profile, token: 'registry-token' })
  const opening = ensureGatewayForAgent('owl', 'default')
  failReconnect(new Error('WebSocket closed before the handshake'))
  await reconnect

  await expect(opening).resolves.toBe(true)
  expect(dials.slice(1)).toEqual([expect.objectContaining({ connectionId: 'owl', wake: true })])
})
