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

    signedOut = false
    connectionState = 'closed'
    connect = vi.fn(async () => {
      this.connectionState = 'open'
    })
    request = vi.fn(async () => ({}))
    close = vi.fn(() => {
      this.connectionState = 'closed'
    })
    onEvent = vi.fn(() => () => {})
    onState = vi.fn(() => () => {})
  },
  setApiRequestConnection: vi.fn()
}))
vi.mock('@/store/session', () => ({
  setConnection: vi.fn(),
  setGatewayState: vi.fn()
}))
vi.mock('@/store/sidebar-snapshot', () => ({ clearAllSidebarSnapshots: vi.fn() }))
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
const { $connectionsRegistry } = await import('./connection-registry-state')
const { $signedOutMachines, signInToGateway } = await import('./machine-sign-in')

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

it('signing in again keeps an agent on the same login mid-reply, and only success redials the refused one', async () => {
  vi.useRealTimers()
  const login = vi.fn()

  Object.assign(window.hermesDesktop!, {
    oauthLoginConnectionConfig: login,
    // What an explicit sign-out does: main closes every chat on that login.
    oauthLogoutConnectionConfig: vi.fn(async () => sockets.forEach(socket => (socket.connectionState = 'closed')))
  })
  $connectionsRegistry.set({
    connections: [{ authMode: 'oauth', id: 'team', kind: 'remote', label: 'Team box', url: 'https://team.example' }],
    primary: 'local',
    version: 2
  } as never)

  try {
    await openGatewayForAgent('team', 'default')
    const streaming = sockets.at(-1)!
    expired = true
    await expect(openGatewayForAgent('team', 'coder')).rejects.toMatchObject({ needsOauthLogin: true })
    const refused = sockets.at(-1)!
    expect(refused).not.toBe(streaming)

    login.mockResolvedValueOnce({ cancelled: true, connected: false, ok: false })
    $signedOutMachines.get().team()
    await vi.waitFor(() => expect(login).toHaveBeenCalledTimes(1), { timeout: 10_000 })
    // Let the cancelled attempt settle, so the next click is not taken for a repeat of it.
    await new Promise(resolve => setTimeout(resolve, 0))
    expect([streaming.connectionState, refused.connectionState]).toEqual(['open', 'closed'])

    login.mockImplementationOnce(async () => {
      expired = false

      return { connected: true, ok: true }
    })
    $signedOutMachines.get().team()
    await vi.waitFor(() => expect(refused.connectionState).toBe('open'), { timeout: 10_000 })
    expect(streaming.connectionState).toBe('open')
  } finally {
    $connectionsRegistry.set(null)
    $signedOutMachines.set({})
  }
})

it('signing in from one chat reconnects every refused agent of that machine, even once that chat was left', async () => {
  vi.useRealTimers()
  const url = 'https://team.example'

  Object.assign(window.hermesDesktop!, {
    oauthLoginConnectionConfig: vi.fn(async () => {
      expired = false

      return { connected: true, ok: true }
    })
  })
  $connectionsRegistry.set({
    connections: [{ authMode: 'oauth', id: 'team', kind: 'remote', label: 'Team box', url }],
    primary: 'local',
    version: 2
  } as never)

  try {
    expired = true
    await expect(openGatewayForAgent('team', 'default')).rejects.toMatchObject({ needsOauthLogin: true })
    await expect(openGatewayForAgent('team', 'coder')).rejects.toMatchObject({ needsOauthLogin: true })
    const refused = sockets.slice(-2)
    expect(refused.map(socket => socket.connectionState)).toEqual(['closed', 'closed'])

    // The chat's own button; by the time the window closes the person is in another chat.
    await expect(signInToGateway({ connectionId: 'team', url }, () => false)).resolves.toBe(false)
    await vi.waitFor(() => expect(refused.map(socket => socket.connectionState)).toEqual(['open', 'open']), {
      timeout: 10_000
    })
  } finally {
    $connectionsRegistry.set(null)
    $signedOutMachines.set({})
  }
})
