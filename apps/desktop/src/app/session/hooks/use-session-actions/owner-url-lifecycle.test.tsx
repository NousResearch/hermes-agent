import { act, cleanup, render } from '@testing-library/react'
import { useEffect, useRef } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { deleteSession, getLatestSessionMessages, type SessionInfo } from '@/hermes'
import { createClientSessionState } from '@/lib/chat-runtime'
import * as gateways from '@/store/gateway'
import { $activeGatewayProfile, $showAllProfiles } from '@/store/profile'
import {
  $messages,
  $selectedStoredSessionId,
  _resetSessionOwnerHintsForTests,
  setMessages,
  setSelectedStoredSessionId,
  setSessions
} from '@/store/session'
import type { SessionOwnerRoute } from '@/store/session-request-router'
import { clearAllSessionStates, publishSessionState } from '@/store/session-states'

import type { ClientSessionState } from '../../../types'

import { useSessionActions } from './index'

vi.mock('@/app/contrib/hooks/use-background-sync', () => ({ resetLiveRuntimeTracking: vi.fn() }))
vi.mock('@/hermes', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  deleteSession: vi.fn(async () => ({ deleted: true })),
  getLatestSessionMessages: vi.fn(async () => ({ messages: [], session_id: 'shared-id' })),
  getProfiles: vi.fn(async () => ({ profiles: [{ name: 'default' }, { name: 'work' }] }))
}))

type Actions = ReturnType<typeof useSessionActions>

const navigateMock = vi.fn()
const ambientRequest = vi.fn(async () => ({}) as never)

function Harness({
  initialRuntimeByStored,
  initialStates,
  onReady,
  selectedStoredSessionId = null
}: {
  initialRuntimeByStored?: Map<string, string>
  initialStates?: Map<string, ClientSessionState>
  onReady: (actions: Actions) => void
  selectedStoredSessionId?: null | string
}) {
  const states = useRef(initialStates ?? new Map<string, ClientSessionState>())
  const activeSessionIdRef = useRef<string | null>(null)
  const busyRef = useRef(false)
  const creatingSessionRef = useRef(false)
  const runtimeIdByStoredSessionIdRef = useRef(initialRuntimeByStored ?? new Map<string, string>())
  const selectedStoredSessionIdRef = useRef<string | null>(selectedStoredSessionId)

  const actions = useSessionActions({
    activeSessionId: activeSessionIdRef.current,
    activeSessionIdRef,
    busyRef,
    creatingSessionRef,
    ensureSessionState: () => createClientSessionState(null),
    getRouteToken: () => 'token',
    getRoutedStoredSessionId: () => selectedStoredSessionIdRef.current,
    navigate: navigateMock as never,
    requestGateway: ambientRequest,
    resetViewSync: vi.fn(),
    routedSessionId: selectedStoredSessionId,
    runtimeIdByStoredSessionIdRef,
    selectedStoredSessionId,
    selectedStoredSessionIdRef,
    sessionStateByRuntimeIdRef: states,
    syncSessionStateToView: vi.fn(),
    updateSessionState: (id, updater, storedId) => {
      const next = updater(states.current.get(id) ?? createClientSessionState(storedId ?? null))
      states.current.set(id, next)
      publishSessionState(id, next)

      return next
    }
  })

  useEffect(() => onReady(actions), [actions, onReady])

  return null
}

describe('session owner URL lifecycle (A1, A2, A4)', () => {
  beforeEach(() => {
    vi.clearAllMocks()
    navigateMock.mockClear()
    ambientRequest.mockClear()
    clearAllSessionStates()
    _resetSessionOwnerHintsForTests()
    setSessions([])
    setMessages([])
    setSelectedStoredSessionId(null)
    $activeGatewayProfile.set('default')
    $showAllProfiles.set(true)
    window.document.documentElement.dataset.hermesDesktopHost = 'browser'
    window.history.replaceState(null, '', '/#/')
    vi.spyOn(gateways, 'openGatewayForAgent').mockResolvedValue(undefined)
    vi.spyOn(gateways, 'openGatewayForProfile').mockResolvedValue(undefined)
  })

  afterEach(() => {
    cleanup()
    clearAllSessionStates()
    _resetSessionOwnerHintsForTests()
    delete window.document.documentElement.dataset.hermesDesktopHost
    window.history.replaceState(null, '', '/#/')
    vi.restoreAllMocks()
  })

  it('A1: switching same stored id from Work to Mini bypasses Work warm cache and drops Work pending messages', async () => {
    const workOwner: SessionOwnerRoute = { connectionId: 'local', profile: 'work' }
    const miniOwner: SessionOwnerRoute = { connectionId: 'mini', profile: 'research' }
    const calls: Array<{
      connectionId: null | string
      method: string
      params: Record<string, unknown>
      profile: null | string
    }> = []

    vi.spyOn(gateways, 'requestGatewayForAgent').mockImplementation(
      async (connectionId, profile, method, params = {}) => {
        calls.push({ connectionId, method, params, profile })

        if (method === 'session.resume') {
          if (connectionId === 'local' && profile === 'work') {
            return {
              info: { stored_session_id: 'shared-id' },
              messages: [{ content: 'Work reply', role: 'assistant' }],
              resumed: 'shared-id',
              session_id: 'rt-work'
            } as never
          }

          return {
            info: { stored_session_id: 'shared-id' },
            messages: [{ content: 'Mini reply', role: 'assistant' }],
            resumed: 'shared-id',
            session_id: 'rt-mini'
          } as never
        }

        return {} as never
      }
    )

    vi.mocked(getLatestSessionMessages).mockImplementation(async (_id, scope) => {
      const conn = typeof scope === 'object' && scope ? scope.connectionId : 'local'

      return {
        messages: [{ content: conn === 'mini' ? 'Mini reply' : 'Work reply', role: 'assistant' }],
        session_id: 'shared-id'
      } as never
    })

    setSessions([
      { connection_id: 'local', id: 'shared-id', message_count: 1, profile: 'work' } as SessionInfo,
      { connection_id: 'mini', id: 'shared-id', message_count: 1, profile: 'research' } as SessionInfo
    ])

    let actions!: Actions
    render(
      <Harness
        onReady={next => {
          actions = next
        }}
        selectedStoredSessionId="shared-id"
      />
    )

    await act(async () => {
      await actions.resumeSession('shared-id', true, workOwner)
    })

    // Simulate a local pending user turn sitting on Work's transcript before URL switches to Mini.
    setMessages([
      ...$messages.get(),
      { id: 'pending-work-1', parts: [{ text: 'Work unsent draft turn', type: 'text' }], role: 'user' }
    ])
    calls.length = 0

    await act(async () => {
      await actions.resumeSession('shared-id', true, miniOwner)
    })

    expect(calls.some(call => call.connectionId === 'mini' && call.method === 'session.activate')).toBe(false)
    expect(
      calls.some(
        call => call.connectionId === 'mini' && call.profile === 'research' && call.method === 'session.resume'
      )
    ).toBe(true)
    expect(
      $messages.get().flatMap(message => message.parts.filter(part => part.type === 'text').map(part => part.text))
    ).toEqual(['Mini reply'])
  })

  it('A2: closing Settings after a remote deep link with no persisted owner hint restores the owner-bearing URL', async () => {
    const remoteOwner: SessionOwnerRoute = { connectionId: 'dados-fly', profile: 'research' }

    vi.spyOn(gateways, 'requestGatewayForAgent').mockResolvedValue({
      info: { stored_session_id: 'remote-1' },
      messages: [{ content: 'Remote reply', role: 'assistant' }],
      resumed: 'remote-1',
      session_id: 'rt-remote'
    } as never)

    vi.mocked(getLatestSessionMessages).mockResolvedValue({
      messages: [{ content: 'Remote reply', role: 'assistant' }],
      session_id: 'remote-1'
    } as never)

    let actions!: Actions
    const { rerender } = render(
      <Harness
        onReady={next => {
          actions = next
        }}
        selectedStoredSessionId={null}
      />
    )

    await act(async () => {
      await actions.resumeSession('remote-1', true, remoteOwner)
    })

    rerender(
      <Harness
        onReady={next => {
          actions = next
        }}
        selectedStoredSessionId="remote-1"
      />
    )
    navigateMock.mockClear()

    act(() => {
      actions.closeSettings()
    })

    expect(navigateMock).toHaveBeenCalledWith('/remote-1?connection=dados-fly&profile=research')
  })

  it('A4: failed delete rollback preserves the remote session owner in the restored URL', async () => {
    const remoteRow = {
      connection_id: 'dados-fly',
      id: 'remote-1',
      message_count: 1,
      profile: 'research'
    } as SessionInfo
    setSessions([remoteRow])
    setSelectedStoredSessionId('remote-1')
    $selectedStoredSessionId.set('remote-1')
    vi.mocked(deleteSession).mockRejectedValueOnce(new Error('network error'))

    let actions!: Actions
    render(
      <Harness
        onReady={next => {
          actions = next
        }}
        selectedStoredSessionId="remote-1"
      />
    )

    await act(async () => {
      await actions.removeSession('remote-1')
    })

    expect(navigateMock).toHaveBeenLastCalledWith('/remote-1?connection=dados-fly&profile=research', {
      replace: true
    })
  })

  it('A1: an unowned warm cache entry is never reused when resuming the same stored id for an explicit owner', async () => {
    const miniOwner: SessionOwnerRoute = { connectionId: 'mini', profile: 'research' }
    const calls: Array<{ connectionId: null | string; method: string; profile: null | string }> = []

    vi.spyOn(gateways, 'requestGatewayForAgent').mockImplementation(async (connectionId, profile, method) => {
      calls.push({ connectionId, method, profile })

      if (method === 'session.resume') {
        return {
          info: { stored_session_id: 'shared-id' },
          messages: [{ content: 'Mini reply', role: 'assistant' }],
          resumed: 'shared-id',
          session_id: 'rt-mini'
        } as never
      }

      return {} as never
    })

    vi.mocked(getLatestSessionMessages).mockResolvedValue({
      messages: [{ content: 'Mini reply', role: 'assistant' }],
      session_id: 'shared-id'
    } as never)

    const preseededRuntimeByStored = new Map([['shared-id', 'rt-unowned']])
    const preseededStates = new Map<string, ClientSessionState>([
      [
        'rt-unowned',
        {
          ...createClientSessionState('shared-id'),
          messages: [{ id: 'work-1', parts: [{ text: 'Unowned branch draft', type: 'text' }], role: 'assistant' }]
        }
      ]
    ])
    setMessages([{ id: 'pending-1', parts: [{ text: 'Pending work turn', type: 'text' }], role: 'user' }])

    let actions!: Actions
    render(
      <Harness
        initialRuntimeByStored={preseededRuntimeByStored}
        initialStates={preseededStates}
        onReady={next => {
          actions = next
        }}
        selectedStoredSessionId="shared-id"
      />
    )

    await act(async () => {
      await actions.resumeSession('shared-id', true, miniOwner)
    })

    expect(calls.some(call => call.connectionId === 'mini' && call.method === 'session.activate')).toBe(false)
    expect(
      calls.some(
        call => call.connectionId === 'mini' && call.profile === 'research' && call.method === 'session.resume'
      )
    ).toBe(true)
    expect(
      $messages.get().flatMap(message => message.parts.filter(part => part.type === 'text').map(part => part.text))
    ).toEqual(['Mini reply'])
  })

  it('A5: legacy bare-profile runtimes do not coerce to local ?profile= on closeSettings', () => {
    const preseededRuntimeByStored = new Map([['legacy-1', 'rt-legacy']])
    const preseededStates = new Map<string, ClientSessionState>([
      ['rt-legacy', { ...createClientSessionState('legacy-1'), owner: 'work' }]
    ])

    let actions!: Actions
    render(
      <Harness
        initialRuntimeByStored={preseededRuntimeByStored}
        initialStates={preseededStates}
        onReady={next => {
          actions = next
        }}
        selectedStoredSessionId="legacy-1"
      />
    )

    navigateMock.mockClear()
    act(() => {
      actions.closeSettings()
    })

    expect(navigateMock).toHaveBeenCalledWith('/legacy-1')
  })
})
