import { GatewayReauthRequiredError } from '@hermes/shared'
import { useStore } from '@nanostores/react'
import { act, cleanup, render, renderHook } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { useRouteResume } from '@/app/session/hooks/use-route-resume'
import { $historySignIn, offerHistorySignIn } from '@/app/session/hooks/use-session-actions/transcript-reauth'
import { useRemoteSetup } from '@/components/remote-setup/use-remote-setup'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { closeSecondaryGateways, gatewayRouteState, openGatewayForAgent } from '@/store/gateway'
import { $signedOutMachines } from '@/store/machine-sign-in'
import { clearNotifications } from '@/store/notifications'
import { $gatewayState, $sessionResumeRequest, setConnection } from '@/store/session'
import { FakeWebSocket } from '@/test/fake-gateway-socket'

import { takeGatewaySurvivor } from './gateway-hmr-survivor'
import { useGatewayBoot } from './use-gateway-boot'

const url = 'https://team.example'
const owner = { connectionId: 'team', profile: 'default' }
const signedOut = () => new GatewayReauthRequiredError('You are not signed in to this machine.')

type Change = { connectionId: string; reason: 'removed' | 'saved' | 'signed-in' | 'updated' }

let broadcast: (change: Change) => void
/** Main's two halves: the machine's current login, and the one this window dials with. */
let machineLogin: null | string
let windowLogin: null | string
const dials = vi.fn()
const login = vi.fn()

const ownSocket = {
  authMode: 'token',
  baseUrl: 'http://127.0.0.1:9119',
  connectionId: 'local',
  mode: 'local',
  profile: 'default',
  registryScoped: true,
  token: 't',
  wsUrl: 'ws://127.0.0.1:9119/api/ws?token=t'
}

const resumeSession = vi.fn(async () => {
  $historySignIn.set(null)
  await openGatewayForAgent('team', 'default', { spawnPriority: 'foreground' }).catch(() => undefined)
})

/** The window with the chat: its real socket owner and its real route recovery. */
function ChatWindow() {
  useGatewayBoot({
    beforeConnectionSwitch: () => undefined,
    handleGatewayEvent: () => undefined,
    handleServerRequest: () => false,
    onConnectionReady: () => undefined,
    onGatewayReady: () => undefined,
    refreshHermesConfig: async () => undefined,
    refreshSessions: async () => undefined
  })
  useRouteResume({
    activeSessionId: null,
    activeSessionIdRef: { current: null },
    creatingSessionRef: { current: false },
    currentView: 'chat',
    freshDraftReady: false,
    gatewayState: useStore($gatewayState),
    locationPathname: '/chat-1',
    resumeExhaustedSessionId: null,
    resumeFailedSessionId: null,
    resumeSession,
    routedSessionId: 'chat-1',
    runtimeIdByStoredSessionIdRef: { current: new Map() },
    selectedStoredSessionId: 'chat-1',
    selectedStoredSessionIdRef: { current: 'chat-1' },
    sessionResumeRequest: useStore($sessionResumeRequest),
    startFreshSessionDraft: () => undefined
  })

  return null
}

const until = (check: () => void) => act(() => vi.waitFor(check, { timeout: 10_000 }))
/** Lets everything a sign-in or a broadcast started run, for the cases where nothing may start. */
const settle = () => act(() => new Promise<void>(resolve => setTimeout(resolve, 100)))

/** Settings → Machines, open on the saved machine in some window; nothing in the entry is changed. */
async function signInThroughMachines(address = url) {
  const { result } = renderHook(() =>
    useRemoteSetup({
      host: 'registry',
      oauthLoginIdentity: () => ({ authMode: 'oauth', connectionId: 'team', kind: 'remote' }),
      onNotice: () => undefined
    })
  )

  act(() => result.current.reset({ authMode: 'oauth', oauthConnected: false, url: address }))
  await act(() => result.current.signIn())
}

beforeEach(async () => {
  takeGatewaySurvivor()?.gateway.close()
  closeSecondaryGateways()
  vi.stubGlobal('WebSocket', FakeWebSocket)
  FakeWebSocket.mode = 'open'
  FakeWebSocket.instances = []
  machineLogin = null
  windowLogin = null
  dials.mockClear()
  resumeSession.mockClear()
  $sessionResumeRequest.set(null)
  $gatewayState.set('idle')
  login.mockReset().mockImplementation(async (address: string) => {
    machineLogin = 'new'

    if (address === url) {
      broadcast({ connectionId: 'team', reason: 'signed-in' })
    }

    return { connected: true, ok: true }
  })
  vi.stubGlobal('hermesDesktop', {
    connections: {
      adoptSignIn: async () => void (windowLogin = machineLogin),
      list: async () => $connectionsRegistry.get(),
      onChanged: (callback: typeof broadcast) => {
        broadcast = callback

        return () => undefined
      }
    },
    getBootProgress: async () => ({
      error: null,
      message: '',
      phase: 'init',
      progress: 0,
      running: true,
      timestamp: 0
    }),
    getConnection: async () => ownSocket,
    getConnectionFor: async ({ connectionId }: { connectionId: string }) =>
      connectionId === 'team'
        ? { ...ownSocket, authMode: 'oauth', baseUrl: url, connectionId, mode: 'remote' }
        : ownSocket,
    getGatewayWsUrl: async () => ownSocket.wsUrl,
    getGatewayWsUrlFor: async ({ connectionId }: { connectionId: string }) => {
      if (connectionId !== 'team') {
        return ownSocket.wsUrl
      }

      dials()

      // As electron/remote-logins.ts: a login made elsewhere is refused until this window takes it up.
      if (!machineLogin || windowLogin !== machineLogin) {
        throw signedOut()
      }

      return 'wss://team.example/api/ws?ticket=x'
    },
    oauthLoginConnectionConfig: login,
    onBackendExit: () => () => undefined,
    onBootProgress: () => () => undefined,
    onWindowStateChanged: () => () => undefined,
    profile: { get: async () => ({ profile: 'default' }) },
    revalidateConnection: async () => ({ ok: true, rebuilt: false })
  })
  $connectionsRegistry.set({
    connections: [
      { id: 'local', kind: 'local', label: 'Local', tokenPreview: null, tokenSet: false },
      { authMode: 'oauth', id: 'team', kind: 'remote', label: 'Team box', tokenPreview: null, tokenSet: false, url }
    ],
    primary: 'local',
    secureTokenStorage: true,
    version: 2
  })

  render(<ChatWindow />)
  await until(() => expect($gatewayState.get()).toBe('open'))
  // The chat's machine refuses the sign-in, and the chat now shows the prompt.
  await act(() => openGatewayForAgent('team', 'default', { spawnPriority: 'foreground' }).catch(() => undefined))
  expect($signedOutMachines.get().team).toBeTruthy()
  offerHistorySignIn({ error: signedOut(), isCurrent: () => true, owner, scope: owner, storedSessionId: 'chat-1' })
  expect($historySignIn.get()?.storedSessionId).toBe('chat-1')
  dials.mockClear()
  resumeSession.mockClear()
})

afterEach(() => {
  cleanup()
  takeGatewaySurvivor()?.gateway.close()
  closeSecondaryGateways()
  vi.unstubAllGlobals()
  clearNotifications()
  $historySignIn.set(null)
  $signedOutMachines.set({})
  $connectionsRegistry.set(null)
  $sessionResumeRequest.set(null)
  setConnection(null)
})

it('a sign-in through Settings → Machines brings the parked chat of another window back, once', async () => {
  await signInThroughMachines()
  await until(() => expect(resumeSession).toHaveBeenCalled())
  await until(() => expect(gatewayRouteState('team', 'default').open).toBe(true))
  await settle()

  expect($historySignIn.get()).toBeNull()
  expect($signedOutMachines.get()).toEqual({})
  expect(resumeSession).toHaveBeenCalledExactlyOnceWith('chat-1', true, owner)
  expect(dials).toHaveBeenCalledTimes(1)
})

it.each([
  ['cancelled', url, { cancelled: true, connected: false, ok: false }],
  ['failed', url, { connected: false, error: 'denied', ok: false }],
  ['for another address', 'https://other.example', null]
])(
  'a sign-in that was %s leaves the parked chat alone, and so does an ordinary save',
  async (_name, address, result) => {
    if (result) {
      login.mockResolvedValue(result)
    }

    await signInThroughMachines(address)
    act(() => broadcast({ connectionId: 'team', reason: 'saved' }))
    await settle()

    expect(login).toHaveBeenCalledTimes(1)
    expect(dials).not.toHaveBeenCalled()
    expect(resumeSession).not.toHaveBeenCalled()
    expect($historySignIn.get()).not.toBeNull()
  }
)

it('the prompt does not outlive a reconnect of its machine, whatever caused it', async () => {
  // A history read alone was refused, so no socket ever marked the machine.
  $signedOutMachines.set({})
  machineLogin = windowLogin = 'renewed'
  await act(() => openGatewayForAgent('team', 'default', { spawnPriority: 'foreground' }))
  await settle()

  expect($historySignIn.get()).toBeNull()
  expect(resumeSession).toHaveBeenCalledTimes(1)
})
