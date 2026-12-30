// The import lands in the new profile on a fresh chat, and opening that chat clears ordinary notices. The real
// session actions and fresh-chat handling are mounted here, so a notice shown too early is lost as in the app.
import { cleanup, render, waitFor } from '@testing-library/react'
import type { MutableRefObject } from 'react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { useFreshSessionRequest } from '@/app/contrib/wiring-effects'
import { useSessionActions } from '@/app/session/hooks/use-session-actions'
import type { ClientSessionState } from '@/app/types'
import { importProfileArchive } from '@/hermes'
import { translateNow } from '@/i18n'

import { closeSecondaryGateways } from './gateway'
import { $notifications, clearNotifications } from './notifications'
import { $activeGatewayProfile, $freshSessionRequest } from './profile'
import { runImportProfileFlow } from './profile-share'

vi.mock('@/hermes', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  HermesGateway: class {
    connectionState = 'closed'
    close = vi.fn()
    connect = async () => {
      this.connectionState = 'open'
    }
    onEvent = () => () => {}
    onState = () => () => {}
    request = async () => ({})
  },
  getProfiles: vi.fn(async () => ({ profiles: [] })),
  importProfileArchive: vi.fn(),
  setApiRequestProfile: vi.fn()
}))

const freshChats = vi.fn()

function ChatController() {
  const ref = <T,>(value: T): MutableRefObject<T> => ({ current: value })

  const { startFreshSessionDraft } = useSessionActions({
    activeSessionId: null,
    activeSessionIdRef: ref<string | null>(null),
    busyRef: ref(false),
    creatingSessionRef: ref(false),
    ensureSessionState: () => ({}) as ClientSessionState,
    getRouteToken: () => 'token',
    getRoutedStoredSessionId: () => null,
    navigate: freshChats as never,
    requestGateway: vi.fn().mockResolvedValue(undefined),
    resetViewSync: vi.fn(),
    routedSessionId: null,
    runtimeIdByStoredSessionIdRef: ref(new Map<string, string>()),
    selectedStoredSessionId: null,
    selectedStoredSessionIdRef: ref<string | null>(null),
    sessionStateByRuntimeIdRef: ref(new Map<string, ClientSessionState>()),
    syncSessionStateToView: vi.fn(),
    updateSessionState: () => ({}) as ClientSessionState
  })

  useFreshSessionRequest(startFreshSessionDraft)

  return null
}

beforeEach(() => {
  clearNotifications()
  freshChats.mockClear()
  $activeGatewayProfile.set('default')
  window.hermesDesktop = {
    getConnection: async (profile: string) => ({
      mode: 'local',
      profile,
      token: 'tok-TEST',
      wsUrl: `wss://${profile}.invalid/ws`
    }),
    selectPaths: async () => ['/tmp/in.tar.gz']
  } as unknown as Window['hermesDesktop']
})

afterEach(() => {
  cleanup()
  closeSecondaryGateways()
  clearNotifications()
  $activeGatewayProfile.set('default')
  Reflect.deleteProperty(window, 'hermesDesktop')
  vi.useRealTimers()
})

it.each([
  { leftOut: ['secrets.command', 'lsp.trusted_workspaces'], shown: ['secrets.command, lsp.trusted_workspaces'] },
  { leftOut: [], shown: [] },
  { leftOut: undefined, shown: [] } // an older backend
])('keeps naming the settings an import left out once the fresh chat is open: $leftOut', async ({ leftOut, shown }) => {
  vi.mocked(importProfileArchive).mockResolvedValueOnce({
    desktop: null,
    left_out: leftOut,
    name: 'imported',
    ok: true,
    path: '/tmp/p'
  })
  const request = $freshSessionRequest.get()
  render(<ChatController />)
  vi.useFakeTimers({ shouldAdvanceTime: true })

  await expect(runImportProfileFlow()).resolves.toBe('imported')
  await waitFor(() => expect($activeGatewayProfile.get()).toBe('imported'))
  expect($freshSessionRequest.get()).toBe(request + 1)
  await waitFor(() => expect(freshChats).toHaveBeenCalledTimes(1))

  await vi.advanceTimersByTimeAsync(60_000)
  const named = $notifications.get().filter(n => n.title === translateNow('profiles.importLeftOut'))
  expect(named.map(n => n.message)).toEqual(shown)
})
