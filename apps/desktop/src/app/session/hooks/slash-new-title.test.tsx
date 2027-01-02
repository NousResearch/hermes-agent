import { act, cleanup, renderHook } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { createClientSessionState } from '@/lib/chat-runtime'
import { requestGatewayForAgent } from '@/store/gateway'
import { $activeGatewayProfile, $newChatConnectionId, $newChatProfile, $newChatRoute } from '@/store/profile'
import { $sessions, setActiveSessionId, setSessions } from '@/store/session'

import { useSlashCommand } from './use-prompt-actions/slash'
import { useSessionActions } from './use-session-actions'

vi.mock('@/store/profile', async original => ({
  ...(await original<Record<string, unknown>>()),
  ensureGatewayAgent: vi.fn(async () => undefined),
  ensureGatewayProfile: vi.fn(async () => undefined)
}))
vi.mock('@/store/gateway', async original => ({
  ...(await original<Record<string, unknown>>()),
  activeGatewayConnectionId: vi.fn(() => 'local'),
  requestGatewayForAgent: vi.fn(),
  retainGatewayForAgent: vi.fn(async () => () => undefined)
}))

function mount() {
  const ref = <T,>(current: T) => ({ current })
  const state = createClientSessionState()

  const actions = renderHook(() =>
    useSessionActions({
      activeSessionId: 'old-runtime',
      activeSessionIdRef: ref<string | null>('old-runtime'),
      busyRef: ref(false),
      creatingSessionRef: ref(false),
      ensureSessionState: () => state,
      getRouteToken: () => 'route',
      getRoutedStoredSessionId: () => null,
      navigate: vi.fn(),
      requestGateway: vi.fn(async () => ({})) as never,
      resetViewSync: vi.fn(),
      routedSessionId: null,
      runtimeIdByStoredSessionIdRef: ref(new Map()),
      selectedStoredSessionId: null,
      selectedStoredSessionIdRef: ref<string | null>(null),
      sessionStateByRuntimeIdRef: ref(new Map()),
      syncSessionStateToView: vi.fn(),
      updateSessionState: () => state
    })
  )

  const slash = renderHook(() =>
    useSlashCommand({
      activeSessionIdRef: { current: 'old-runtime' },
      busyRef: { current: false },
      selectedStoredSessionIdRef: { current: null },
      startFreshSessionDraft: actions.result.current.startFreshSessionDraft,
      requestGateway: vi.fn(async () => ({})),
      copy: {},
      getRoutedStoredSessionId: () => null,
      getRuntimeIdForStoredSession: () => null
    } as never)
  )

  return { actions: actions.result, slash: slash.result }
}

const sessionCalls = () => vi.mocked(requestGatewayForAgent).mock.calls.filter(call => call[2].startsWith('session.'))
const methods = () => sessionCalls().map(call => call[2])

beforeEach(() => {
  $newChatRoute.set({ connectionId: 'local', profile: 'default' })
  $newChatProfile.set('default')
  $newChatConnectionId.set('local')
  $activeGatewayProfile.set('default')
  setSessions([])
  setActiveSessionId('old-runtime')
  vi.mocked(requestGatewayForAgent).mockImplementation((async (_c: string, _p: string, method: string) =>
    method === 'session.title'
      ? { title: 'Quarterly planning' }
      : {
          session_id: 'created',
          stored_session_id: 'created-stored',
          info: {}
        }) as never)
})

afterEach(() => {
  cleanup()
  $newChatRoute.set(null)
  $newChatProfile.set(null)
  $newChatConnectionId.set(null)
  setActiveSessionId(null)
  setSessions([])
  vi.clearAllMocks()
})

it('titles the chat `/new <name>` opens when its first message creates it', async () => {
  const { actions, slash } = mount()

  await act(() => slash.current('/new Quarterly planning'))
  await act(() => actions.current.createBackendSessionForSend('hello'))

  // A rename after the create, never `session.create`'s `title` (that attaches to a same-named chat).
  expect(methods()).toEqual(['session.create', 'session.title'])
  expect(sessionCalls()[0][3]).not.toHaveProperty('title')
  expect(requestGatewayForAgent).toHaveBeenLastCalledWith('local', 'default', 'session.title', {
    session_id: 'created',
    title: 'Quarterly planning'
  })
  expect($sessions.get().find(row => row.id === 'created-stored')?.title).toBe('Quarterly planning')
})

// `preserveProfileSwitch` is the rail's re-issue: a profile's New chat (newSessionInProfile).
it.each([
  { name: 'a plain New chat', options: undefined },
  { name: "a profile's New chat", options: { preserveProfileSwitch: true } }
])('leaves $name opened after `/new <name>` untitled', async ({ options }) => {
  const { actions, slash } = mount()

  await act(() => slash.current('/new Quarterly planning'))
  act(() => actions.current.startFreshSessionDraft(options))
  await act(() => actions.current.createBackendSessionForSend('hello'))

  expect(methods()).toEqual(['session.create'])
})
