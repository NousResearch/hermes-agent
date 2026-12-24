// @vitest-environment jsdom
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { unwrapCloudSignInIpc } from '../../../shared/src/cloud-signin-ipc'
import { withCloudSignInSentinel } from '../../electron/cloud-auth-errors'

// #174323: a remote OAuth gateway whose session expired answers the ws-ticket mint 401 no_cookie.
// Main's connection handlers are wrapped as in main.ts; the "IPC" below keeps only a thrown error's
// message, as Electron does, so what the store sees is what the renderer sees.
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
vi.mock('@/store/session', () => ({
  setConnection: vi.fn(),
  setGatewayState: vi.fn()
}))
vi.mock('@/store/notify-baseline', () => ({
  markNativeNotifyBaseline: vi.fn()
}))

const {
  closeSecondaryGateways,
  configureGatewayRegistry,
  openGatewayForAgent,
  reconnectSecondaryGateways,
  setPrimaryGateway
} = await import('./gateway')

let mints: number
let expired = true
const sockets: Array<{ connectionState: string }> = []

// What gatewayTicketFailure (electron/connection-config.ts) throws for the ticket mint's 401 no_cookie.
// Built by hand: the renderer project must not type-check main's untyped modules.
const mainHandler = withCloudSignInSentinel(async () => {
  mints += 1

  if (!expired) {
    return { port: 6161, profile: 'default' }
  }

  throw Object.assign(new Error('The remote Hermes machine uses OAuth, but you are not signed in.'), {
    isReauthRequired: true,
    needsOauthLogin: true,
    statusCode: 401
  })
})

const ipcInvoke = async () => {
  let envelope

  try {
    envelope = await mainHandler()
  } catch (error) {
    throw new Error((error as Error).message)
  }

  return unwrapCloudSignInIpc(envelope)
}

beforeEach(() => {
  vi.useFakeTimers()
  mints = 0
  expired = false
  sockets.length = 0
  configureGatewayRegistry({ onEvent: vi.fn() })
  closeSecondaryGateways()
  ;(window as unknown as { hermesDesktop: unknown }).hermesDesktop = {
    getConnection: vi.fn(ipcInvoke),
    getConnectionFor: vi.fn(ipcInvoke),
    getGatewayWsUrlFor: vi.fn(async () => 'ws://127.0.0.1:6161/ws')
  }
  setPrimaryGateway({ connectionState: 'open', request: vi.fn(async () => ({})) } as never, 'default')
})

afterEach(() => {
  closeSecondaryGateways()
  vi.useRealTimers()
  delete (window as unknown as { hermesDesktop?: unknown }).hermesDesktop
})

it('parks a secondary whose gateway session expired instead of redialing the ticket mint', async () => {
  expired = true

  const failure = await openGatewayForAgent('remote', 'default').catch((error: unknown) => error)
  const dialed = mints

  expect(dialed).toBeGreaterThan(0)
  expect(failure).toMatchObject({ needsOauthLogin: true })

  // A focus or wake nudge must not redial a session only a new sign-in revives.
  reconnectSecondaryGateways()
  reconnectSecondaryGateways({ forceOpenSockets: true })
  await vi.advanceTimersByTimeAsync(60_000)
  expect(mints).toBe(dialed)
})
