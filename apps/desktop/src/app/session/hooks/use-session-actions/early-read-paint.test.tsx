import { act, cleanup, render, waitFor } from '@testing-library/react'
import { useEffect, useRef } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { createClientSessionState } from '@/lib/chat-runtime'
import { $activeGatewayProfile, $showAllProfiles } from '@/store/profile'
import { $messages, _resetSessionOwnerHintsForTests, setMessages, setSessions } from '@/store/session'
import { clearAllSessionStates, publishSessionState } from '@/store/session-states'

import type { ClientSessionState } from '../../../types'

import { useSessionActions } from './index'

// The first open of an agent's chat swaps the gateway to that agent (a route
// probe plus a descriptor lookup over IPC) while the click-time REST read of the
// transcript is already in flight. The read must paint when it lands, not when
// the swap settles: a cold profile swap costs far more than the read.

const gate = vi.hoisted(() => {
  let release = () => {}
  const reset = () => new Promise<void>(resolve => (release = resolve))

  return { promise: reset(), release: () => release(), reset }
})

vi.mock('@/app/contrib/hooks/use-background-sync', () => ({ resetLiveRuntimeTracking: vi.fn() }))
vi.mock('@/hermes', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  getLatestSessionMessages: vi.fn(async () => ({
    messages: [
      { content: 'FIRST-USER-LINE', id: 1, role: 'user', timestamp: 1 },
      { content: 'first reply', id: 2, role: 'assistant', timestamp: 2 }
    ],
    session_id: 'work-chat'
  }))
}))
vi.mock('./resume-owner', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  openResumeGateway: vi.fn(() => gate.promise)
}))
vi.mock('./utils', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  resolveStoredSession: vi.fn(async () => workRow)
}))

const workRow = { connection_id: 'local', id: 'work-chat', message_count: 2, profile: 'work', title: 'work chat' }

type Resume = ReturnType<typeof useSessionActions>['resumeSession']

function Harness({ onReady }: { onReady: (resume: Resume) => void }) {
  const states = useRef(new Map<string, ClientSessionState>())
  const activeSessionIdRef = useRef<string | null>(null)
  const busyRef = useRef(false)
  const creatingSessionRef = useRef(false)
  const runtimeIdByStoredSessionIdRef = useRef(new Map<string, string>())
  const selectedStoredSessionIdRef = useRef<string | null>(null)

  const actions = useSessionActions({
    activeSessionId: null,
    activeSessionIdRef,
    busyRef,
    creatingSessionRef,
    ensureSessionState: () => createClientSessionState(null),
    getRouteToken: () => 'token',
    getRoutedStoredSessionId: () => null,
    navigate: vi.fn() as never,
    requestGateway: vi.fn(async () => ({}) as never),
    resetViewSync: vi.fn(),
    routedSessionId: null,
    runtimeIdByStoredSessionIdRef,
    selectedStoredSessionId: null,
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

  useEffect(() => onReady(actions.resumeSession), [actions.resumeSession, onReady])

  return null
}

describe('first open of an agent chat', () => {
  beforeEach(() => {
    gate.promise = gate.reset()
    clearAllSessionStates()
    _resetSessionOwnerHintsForTests()
    $showAllProfiles.set(false)
    $activeGatewayProfile.set('default')
    setMessages([])
    setSessions([workRow as never])
  })

  afterEach(() => {
    gate.release()
    cleanup()
    setSessions([])
    setMessages([])
    clearAllSessionStates()
    vi.restoreAllMocks()
  })

  it('paints the click-time transcript read while the gateway swap is still pending', async () => {
    let resume!: Resume
    render(
      <Harness
        onReady={ready => {
          resume = ready
        }}
      />
    )

    act(() => void resume('work-chat', true).catch(() => undefined))

    await waitFor(() =>
      expect($messages.get().map(message => JSON.stringify(message))).toContainEqual(
        expect.stringContaining('FIRST-USER-LINE')
      )
    )
  })
})
