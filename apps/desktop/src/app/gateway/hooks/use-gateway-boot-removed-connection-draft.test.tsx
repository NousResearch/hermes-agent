import { act, cleanup, render } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import type { DesktopConnectionsRegistry } from '@/global'
import { $desktopBoot } from '@/store/boot'
import { type ComposerAttachment, freshDraftScope, stashSessionDraft, takeSessionDraft } from '@/store/composer'
import { $connectionsRegistry, _resetConnectionsForTests } from '@/store/connections'
import { nextFreshDraftKey, parkFreshDraft, resetParkedFreshDrafts } from '@/store/fresh-draft-owners'
import {
  activeGatewayConnectionId,
  closeSecondaryGateways,
  ensureGatewayForAgent,
  isActivePrimary
} from '@/store/gateway'
import { endGatewaySwitch } from '@/store/gateway-switch'
import { $activeGatewayProfile, $newChatProfile, $newChatRoute, $profiles, newChatOwnerKey } from '@/store/profile'
import { $connection, $gatewayState, setActiveSessionId, setSelectedStoredSessionId } from '@/store/session'

import { FakeWebSocket } from '../../../test/fake-gateway-socket'

import { takeGatewaySurvivor } from './gateway-hmr-survivor'
import { useGatewayBoot } from './use-gateway-boot'

vi.mock(import('@/store/terminal-backend-warning'), () => ({
  warnIfTerminalBackendUnavailable: vi.fn(async () => false)
}))

// The mounted hook's real connections-changed listener, driven through the real gateway registry:
// removing the machine whose new chat is on screen (with no explicit draft owner bound) disposes
// its active socket, which moves the active route to the primary. The draft must still be judged
// by the owner that was on screen BEFORE disposal.

type ChangeListener = Parameters<NonNullable<NonNullable<Window['hermesDesktop']['connections']>['onChanged']>>[0]

const primaryConn = {
  authMode: 'token' as const,
  baseUrl: 'https://vps.example.com',
  connectionId: 'primary-vps',
  profile: 'default',
  token: 't',
  wsUrl: 'wss://vps.example.com/api/ws?token=t'
}

const listeners = new Set<ChangeListener>()
const originalWebSocket = globalThis.WebSocket

function fakeDesktop() {
  const registry: DesktopConnectionsRegistry = {
    version: 2,
    primary: primaryConn.connectionId,
    secureTokenStorage: true,
    connections: [
      { id: primaryConn.connectionId, kind: 'remote', label: 'Primary', tokenPreview: null, tokenSet: false },
      { id: 'cloud', kind: 'remote', label: 'Cloud', tokenPreview: null, tokenSet: false },
      { id: 'other', kind: 'remote', label: 'Other', tokenPreview: null, tokenSet: false }
    ]
  }

  return {
    connections: {
      list: vi.fn(async () => registry),
      onChanged: (callback: ChangeListener) => {
        listeners.add(callback)

        return () => listeners.delete(callback)
      },
      setLastUsed: vi.fn(async () => ({ ok: true, registry }))
    },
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
    getConnection: vi.fn(async () => primaryConn),
    getConnectionFor: vi.fn(async ({ connectionId, profile }: { connectionId: string; profile: string }) => ({
      ...primaryConn,
      connectionId,
      profile,
      wsUrl: `wss://${connectionId}.example.com/api/ws?token=t`
    })),
    getGatewayWsUrl: vi.fn(async (conn?: { wsUrl?: string }) => conn?.wsUrl ?? primaryConn.wsUrl),
    onBackendExit: vi.fn(() => () => undefined),
    onBootProgress: vi.fn(() => () => undefined),
    onConnectionApplied: vi.fn(() => () => undefined),
    onPowerResume: vi.fn(() => () => undefined),
    onWindowStateChanged: vi.fn(() => () => undefined),
    profile: { get: vi.fn(async () => ({ profile: 'default' })) },
    revalidateConnection: vi.fn(async () => ({ ok: true, rebuilt: false }))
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

async function flushAsync(ms = 0) {
  await act(async () => {
    await vi.advanceTimersByTimeAsync(ms)
  })
}

function emitChange(connectionId: string, reason: 'removed' | 'saved' | 'updated') {
  act(() => {
    for (const callback of listeners) {
      callback({ connectionId, reason })
    }
  })
}

function dropSurvivor() {
  const survivor = takeGatewaySurvivor()

  try {
    survivor?.gateway.close()
  } catch {
    // ignore
  }
}

function resetStores() {
  closeSecondaryGateways()
  _resetConnectionsForTests()
  $connectionsRegistry.set(null)
  $activeGatewayProfile.set('default')
  $connection.set(null)
  $profiles.set([])
  $newChatProfile.set('')
  $newChatRoute.set(null)
  setActiveSessionId(null)
  setSelectedStoredSessionId(null)
  endGatewaySwitch()
  resetParkedFreshDrafts()
}

const file = (label: string): ComposerAttachment => ({ id: `file:${label}`, kind: 'file', label })
const shown = () => takeSessionDraft(null)

beforeEach(() => {
  dropSurvivor()
  resetStores()
  listeners.clear()
  vi.useFakeTimers()
  FakeWebSocket.mode = 'open'
  FakeWebSocket.instances = []
  FakeWebSocket.pingMode = 'pong'
  ;(globalThis as { WebSocket: unknown }).WebSocket = FakeWebSocket
  ;(window as { hermesDesktop?: unknown }).hermesDesktop = fakeDesktop()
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
  dropSurvivor()
  resetStores()
  vi.useRealTimers()
  ;(globalThis as { WebSocket: unknown }).WebSocket = originalWebSocket
  delete (window as { hermesDesktop?: unknown }).hermesDesktop
})

it('moves the composer off the removed machine new chat on screen, though disposal moves the active route', async () => {
  render(<Harness />)
  await flushAsync()
  expect($gatewayState.get()).toBe('open')

  // Another machine's new-chat draft, parked by an earlier switch.
  const otherKey = nextFreshDraftKey('other::default')
  stashSessionDraft(null, 'typed for Other', [file('other.png')])
  parkFreshDraft()

  // The Cloud machine becomes the active route; its new chat is on screen with no bound owner.
  let opening!: Promise<boolean>
  act(() => {
    opening = ensureGatewayForAgent('cloud', 'default')
  })
  await flushAsync(1000)
  await opening
  expect(activeGatewayConnectionId()).toBe('cloud')

  nextFreshDraftKey()
  const cloudKey = freshDraftScope()
  expect(cloudKey).not.toBe(otherKey)
  expect(newChatOwnerKey()).toBe('cloud::default')
  stashSessionDraft(null, 'typed for Cloud', [file('cloud.png')])

  // A label rename is a pure registry refresh: the draft on screen stays.
  emitChange('cloud', 'saved')
  await flushAsync()
  expect(freshDraftScope()).toBe(cloudKey)
  expect(shown().text).toBe('typed for Cloud')

  // Removing Cloud disposes its active socket (the route falls back to the primary) and must
  // still move the composer to a blank key: nothing of the old endpoint is shown or sent.
  emitChange('cloud', 'removed')
  await flushAsync()
  expect(isActivePrimary()).toBe(true)
  expect(freshDraftScope()).not.toBe(cloudKey)
  expect(shown().text).toBe('')
  expect(shown().attachments).toEqual([])

  // The other machine's parked draft is untouched and still resumes for it.
  expect(nextFreshDraftKey('other::default')).toBe(otherKey)
  expect(shown().text).toBe('typed for Other')
  expect(shown().attachments.map(attachment => attachment.label)).toEqual(['other.png'])
})
