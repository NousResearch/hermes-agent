import { act, cleanup, render } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { $apiRequestScope } from '@/api/client'
import { $desktopBoot } from '@/store/boot'
import { closeSecondaryGateways, primaryGatewayProfile } from '@/store/gateway'
import { $activeGatewayProfile, ensureGatewayAgent } from '@/store/profile'
import { $agentRenamed, type AgentRename } from '@/store/profile-owner-rename'
import {
  $connection,
  $gatewayState,
  $selectedStoredSessionId,
  $sessionResumeRequest,
  $sessions,
  setSessions
} from '@/store/session'
import { $sessionStates } from '@/store/session-states'

import { FakeWebSocket } from '../../../test/fake-gateway-socket'

import { takeGatewaySurvivor } from './gateway-hmr-survivor'
import { useGatewayBoot } from './use-gateway-boot'

// The agent the window's primary socket serves is renamed. Only its name moves: the same machine answers, so
// nothing a machine switch clears (terminals, the overlay's way back, the open chat) may be cleared.

vi.mock(import('@/store/notifications'), async importOriginal => ({
  ...(await importOriginal()),
  notifyError: vi.fn()
}))

vi.mock(import('@/store/terminal-backend-warning'), () => ({
  warnIfTerminalBackendUnavailable: vi.fn(async () => false)
}))

const localAlpha = {
  authMode: 'token' as const,
  baseUrl: 'http://127.0.0.1:9119',
  connectionId: 'local',
  mode: 'local' as const,
  profile: 'alpha',
  token: 'l',
  wsUrl: 'ws://127.0.0.1:9119/api/ws?token=l'
}

const boxAlpha = {
  authMode: 'token' as const,
  baseUrl: 'https://box.example.com',
  connectionId: 'box',
  mode: 'remote' as const,
  profile: 'alpha',
  registryScoped: true,
  token: 'b',
  wsUrl: 'wss://box.example.com/api/ws?token=b'
}

let connectionApplied: null | ((detail?: { renamed: AgentRename }) => void) = null
const beforeConnectionSwitch = vi.fn()

function fakeDesktop() {
  const unsubscribe = () => () => undefined

  return {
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
    getConnection: vi.fn(async (profile?: string) => ({ ...localAlpha, profile: profile ?? 'alpha' })),
    getConnectionFor: vi.fn(async ({ profile }: { connectionId: string; profile: string }) => ({
      ...boxAlpha,
      profile
    })),
    getGatewayWsUrl: vi.fn(async (conn?: { wsUrl?: string }) => conn?.wsUrl ?? localAlpha.wsUrl),
    getVersion: vi.fn(async () => ({ appVersion: 'test' })),
    onBackendExit: vi.fn(unsubscribe),
    onBootProgress: vi.fn(unsubscribe),
    onConnectionApplied: vi.fn((callback: typeof connectionApplied) => {
      connectionApplied = callback

      return () => {
        connectionApplied = null
      }
    }),
    onPowerResume: vi.fn(unsubscribe),
    onWindowStateChanged: vi.fn(unsubscribe),
    profile: { get: vi.fn(async () => ({ profile: 'alpha' })) },
    revalidateConnection: vi.fn(async () => ({ ok: true, rebuilt: false })),
    updates: { check: vi.fn(async () => ({ supported: false })), onProgress: vi.fn(unsubscribe) }
  }
}

function Harness() {
  useGatewayBoot({
    beforeConnectionSwitch,
    handleGatewayEvent: () => undefined,
    handleServerRequest: () => false,
    onConnectionReady: () => undefined,
    onGatewayReady: () => undefined,
    refreshHermesConfig: async () => undefined,
    refreshSessions: async () => undefined
  })

  return null
}

function closeSurvivor() {
  try {
    takeGatewaySurvivor()?.gateway.close()
  } catch {
    // ignore
  }
}

const originalWebSocket = globalThis.WebSocket

beforeEach(() => {
  closeSurvivor()
  closeSecondaryGateways()
  $activeGatewayProfile.set('default')
  $connection.set(null)
  $selectedStoredSessionId.set(null)
  $sessionStates.set({})
  $agentRenamed.set(null)
  beforeConnectionSwitch.mockClear()
  vi.useFakeTimers()
  FakeWebSocket.mode = 'open'
  FakeWebSocket.instances = []
  FakeWebSocket.pingMode = 'pong'
  ;(globalThis as { WebSocket: unknown }).WebSocket = FakeWebSocket
  $gatewayState.set('idle')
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
  closeSurvivor()
  closeSecondaryGateways()
  $connection.set(null)
  vi.useRealTimers()
  ;(globalThis as { WebSocket: unknown }).WebSocket = originalWebSocket
  delete (window as { hermesDesktop?: unknown }).hermesDesktop
})

async function flushAsync() {
  await act(async () => {
    await vi.advanceTimersByTimeAsync(0)
  })
}

async function boot(on: 'box' | 'local', serves = 'alpha') {
  const desktop = fakeDesktop()

  if (serves !== 'alpha') {
    // One gateway serves every agent of this device over the socket the window started with.
    desktop.getConnection.mockImplementation(async (profile = serves) => ({
      ...localAlpha,
      profile,
      sharedPrimary: profile !== serves
    }))
    desktop.profile.get.mockResolvedValue({ profile: serves })
  }

  if (on === 'box') {
    desktop.getConnection.mockResolvedValue(boxAlpha as never)
  }

  ;(window as { hermesDesktop?: unknown }).hermesDesktop = desktop
  render(<Harness />)
  await flushAsync()
  expect(primaryGatewayProfile()).toBe(serves)
  setSessions([{ id: 'open-chat' } as never])
  desktop.getConnection.mockClear()

  return desktop
}

const dials = () => FakeWebSocket.instances.length

it.each([
  ['here', 'local', (rename: AgentRename) => $agentRenamed.set(rename)],
  ['here', 'box', (rename: AgentRename) => $agentRenamed.set(rename)],
  ['in another window', 'local', (rename: AgentRename) => connectionApplied?.({ renamed: rename })]
] as const)('reconnects in place under the new name (renamed %s, on %s)', async (_where, on, announce) => {
  const desktop = await boot(on)
  const before = dials()

  act(() => announce({ connectionId: on, from: 'alpha', to: 'renamed' }))
  await flushAsync()

  expect(dials()).toBe(before + 1)
  expect($gatewayState.get()).toBe('open')
  expect($activeGatewayProfile.get()).toBe('renamed')
  expect($apiRequestScope.get()).toEqual({ connectionId: on, profile: 'renamed' })
  const asked =
    on === 'box'
      ? desktop.getConnectionFor.mock.calls.map(([c]) => c.profile)
      : desktop.getConnection.mock.calls.map(([p]) => p)
  expect(new Set(asked)).toEqual(new Set(['renamed']))
  expect(beforeConnectionSwitch).not.toHaveBeenCalled()
  expect($sessions.get()).toHaveLength(1)
})

it.each([
  ["this device's agent of the same name", 'box', { from: 'alpha', to: 'renamed' }],
  ["Box's agent of the same name", 'local', { connectionId: 'box', from: 'alpha', to: 'renamed' }],
  ['another agent on the machine', 'local', { from: 'beta', to: 'renamed' }]
] as const)('stays connected when %s is renamed (window on %s)', async (_who, on, rename) => {
  await boot(on)
  const before = dials()

  act(() => $agentRenamed.set(rename))
  await flushAsync()

  expect(dials()).toBe(before)
  expect($activeGatewayProfile.get()).toBe('alpha')
  expect(primaryGatewayProfile()).toBe('alpha')
})

// The window started on the default agent and shows alpha over that socket, or over a socket of Box's own.
it.each([
  ['local', 'local', 'renamed'],
  ['local', 'box', 'alpha'],
  ['box', 'box', 'renamed'],
  ['box', 'local', 'alpha']
] as const)('showing an agent of %s, renamed in another window on %s: shows %s', async (shown, on, name) => {
  await boot('local', 'default')
  const opened = ensureGatewayAgent(shown, 'alpha')
  await flushAsync()
  await opened
  expect($apiRequestScope.get()).toEqual({ connectionId: shown, profile: 'alpha' })
  $selectedStoredSessionId.set('open-chat')
  $sessionStates.set({
    run: { messages: [], owner: { connectionId: shown, profile: 'alpha' }, storedSessionId: 'open-chat' } as never
  })
  const asked = $sessionResumeRequest.get()

  act(() => connectionApplied?.({ renamed: { connectionId: on, from: 'alpha', to: 'renamed' } }))
  await flushAsync()
  await flushAsync()

  expect($activeGatewayProfile.get()).toBe(name)
  expect($apiRequestScope.get()).toEqual({ connectionId: shown, profile: name })
  // The socket the window started with keeps its agent.
  expect(primaryGatewayProfile()).toBe('default')
  expect($gatewayState.get()).toBe('open')
  // The open chat's runtime ended with the old name: it loads again under the new one.
  expect($sessionResumeRequest.get()).toEqual(
    name === 'renamed'
      ? expect.objectContaining({ ownerRoute: { connectionId: on, profile: 'renamed' }, sessionId: 'open-chat' })
      : asked
  )
})
