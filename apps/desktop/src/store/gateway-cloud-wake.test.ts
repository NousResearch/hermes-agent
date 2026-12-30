// @vitest-environment jsdom
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

// The user's own open of a connection carries `wake` to its dial (the Webapp reaches a Cloud machine
// first on it, so a sleeping one wakes and a refused Nous login says so); nothing else does. These
// pin the two doors a user's open can take: an activation, and joining a dial already in flight.

const sockets: Array<{ connectionState: string }> = []

vi.mock('@/hermes', () => ({
  HermesGateway: class {
    constructor() {
      sockets.push(this)
    }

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

const {
  closeSecondaryGateways,
  configureGatewayRegistry,
  ensureActiveGatewayOpen,
  ensureGatewayForAgent,
  openGatewayForAgent,
  reconnectSecondaryGateways,
  setPrimaryGateway
} = await import('./gateway')

const { CloudMachineAsleepError, CloudSignInRequiredError } = await import('@/lib/browser-transport')

interface Dial {
  connectionId: string
  profile: string
  wake?: boolean
}

let dials: Dial[]
let answerDial: (dial: Dial) => Promise<unknown>

beforeEach(() => {
  dials = []
  sockets.length = 0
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

it('a user’s open that joins an automatic dial refused for a sleeping machine keeps its own socket', async () => {
  let failReconnect: (error: Error) => void = () => undefined

  answerDial = () =>
    new Promise((_resolve, reject) => {
      failReconnect = reject
    })

  const reconnect = openGatewayForAgent('owl', 'default').catch(() => undefined)
  await vi.waitFor(() => expect(dials).toHaveLength(1))

  answerDial = async ({ profile }) => ({ port: 6161, profile, token: 'registry-token' })
  const opening = ensureGatewayForAgent('owl', 'default')
  // The automatic dial parks the entry (it would have woken the machine); the user's open redoes it.
  failReconnect(new CloudMachineAsleepError('owl', 'Night owl'))
  await reconnect

  await expect(opening).resolves.toBe(true)
  expect(dials.slice(1)).toEqual([expect.objectContaining({ connectionId: 'owl', wake: true })])
  expect(sockets.at(-1)).toMatchObject({ connectionState: 'open' })
  expect((sockets.at(-1) as unknown as { close: ReturnType<typeof vi.fn> }).close).not.toHaveBeenCalled()
})

it('the user’s Reconnect on the machine on screen is their open too: its redial may wake it', async () => {
  await expect(ensureGatewayForAgent('owl', 'default')).resolves.toBe(true)
  sockets.at(-1)!.connectionState = 'closed'
  dials.length = 0

  await ensureActiveGatewayOpen({ explicit: true })
  expect(dials).toEqual([expect.objectContaining({ connectionId: 'owl', wake: true })])
})

it('parks a machine whose Nous login was refused: focus and wake never redial it, the user’s next open does', async () => {
  answerDial = async () => {
    throw new CloudSignInRequiredError('owl')
  }

  await expect(openGatewayForAgent('owl', 'default', { spawnPriority: 'foreground' })).rejects.toBeInstanceOf(
    CloudSignInRequiredError
  )
  const refusedDials = dials.length

  reconnectSecondaryGateways()
  reconnectSecondaryGateways({ forceOpenSockets: true })
  await new Promise(resolve => setTimeout(resolve, 0))
  expect(dials).toHaveLength(refusedDials)

  answerDial = async ({ profile }) => ({ port: 6161, profile, token: 'registry-token' })
  await expect(ensureGatewayForAgent('owl', 'default')).resolves.toBe(true)
  expect(dials.at(-1)).toMatchObject({ connectionId: 'owl', wake: true })
})

it('the user’s Reconnect during the ladder’s own redial joins it, and redoes a failed one with the wake', async () => {
  await expect(ensureGatewayForAgent('owl', 'default')).resolves.toBe(true)
  sockets.at(-1)!.connectionState = 'closed'
  dials.length = 0
  let failLadder: (error: Error) => void = () => undefined

  answerDial = () =>
    new Promise((_resolve, reject) => {
      failLadder = reject
    })
  reconnectSecondaryGateways()
  await vi.waitFor(() => expect(dials).toHaveLength(1))
  expect(dials[0].wake).toBeUndefined()

  answerDial = async ({ profile }) => ({ port: 6161, profile, token: 'registry-token' })
  const reconnect = ensureActiveGatewayOpen({ explicit: true })
  failLadder(new Error('WebSocket closed before the handshake'))
  await reconnect

  expect(dials.slice(1)).toEqual([expect.objectContaining({ connectionId: 'owl', wake: true })])
})

// A cached descriptor, then the ticket mint meets the refused Nous login (Desktop main's structured
// IPC rejection): the user's open still ends in the one Sign in again prompt, never a generic toast.
it('a refusal at the ticket mint, after a cached descriptor, is the one sign-in prompt', async () => {
  const { cloudSignInIpcSentinel, unwrapCloudSignInIpc } = await import('@hermes/shared')
  const { $notifications } = await import('@/store/notifications')
  const { listenForCloudSignIn } = await import('@/lib/cloud-signin')
  const stop = listenForCloudSignIn(() => undefined)
  const desktop = (window as unknown as { hermesDesktop: { getGatewayWsUrlFor: ReturnType<typeof vi.fn> } })
    .hermesDesktop

  desktop.getGatewayWsUrlFor.mockImplementation(async () =>
    unwrapCloudSignInIpc(cloudSignInIpcSentinel({ connectionId: 'owl', detail: 'x', reason: 'insufficient_scope' }))
  )

  answerDial = async ({ profile }) => ({ authMode: 'oauth', baseUrl: 'https://owl.example', profile, wsUrl: '' })

  const opened = await ensureGatewayForAgent('owl', 'default').catch((error: unknown) => error)

  expect(desktop.getGatewayWsUrlFor).toHaveBeenCalled()
  expect(opened === false || opened instanceof CloudSignInRequiredError).toBe(true)
  expect($notifications.get().map(n => n.id)).toEqual(['cloud-signin:owl'])
  stop()
})
