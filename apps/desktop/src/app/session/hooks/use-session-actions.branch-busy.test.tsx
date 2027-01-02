import { cleanup, render, waitFor } from '@testing-library/react'
import type { MutableRefObject } from 'react'
import { useEffect } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { SessionInfo } from '@/hermes'
import type { ChatMessage } from '@/lib/chat-messages'
import { createClientSessionState } from '@/lib/chat-runtime'
import { $notifications, clearNotifications } from '@/store/notifications'
import { setMessages, setSessions } from '@/store/session'

import type { ClientSessionState } from '../../types'

import { useSessionActions } from './use-session-actions'
import type { BranchTarget } from './use-session-actions/options'

vi.mock('@/hermes', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  deleteSession: vi.fn(),
  getSession: vi.fn(),
  getAllSessionMessages: vi.fn(),
  getLatestSessionMessages: vi.fn(),
  listAllProfileSessions: vi.fn(),
  setApiRequestProfile: vi.fn(),
  setSessionArchived: vi.fn()
}))

vi.mock('@/store/profile', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  ensureGatewayAgent: vi.fn().mockResolvedValue(undefined),
  ensureGatewayProfile: vi.fn().mockResolvedValue(undefined)
}))

vi.mock('@/store/gateway', async importOriginal => {
  const original = await importOriginal<Record<string, unknown>>()

  return {
    ...original,
    activeGatewayConnectionId: vi.fn(original.activeGatewayConnectionId as () => null | string),
    requestGatewayForAgent: vi.fn(),
    requestGatewayForProfile: vi.fn(),
    retainGatewayForAgent: vi.fn(async () => () => undefined)
  }
})

vi.mock('@/components/pane-shell/tree/store', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  noteActiveTreeGroup: vi.fn(),
  revealTreePane: vi.fn()
}))

function storedSession(overrides: Partial<SessionInfo> = {}): SessionInfo {
  return {
    ended_at: null,
    id: 'stored-1',
    input_tokens: 0,
    is_active: false,
    last_active: 1,
    message_count: 0,
    model: null,
    output_tokens: 0,
    preview: null,
    source: 'desktop',
    started_at: 1,
    title: 'stored',
    tool_call_count: 0,
    ...overrides
  }
}

function BranchHarness({
  activeSessionId = null,
  busy = false,
  onCurrentReady,
  requestGateway,
  selectedStoredSessionId = null,
  sessionStates
}: {
  activeSessionId?: null | string
  busy?: boolean
  onCurrentReady?: (branchCurrentSession: (messageId?: string, target?: BranchTarget) => Promise<boolean>) => void
  requestGateway: <T>(method: string, params?: Record<string, unknown>) => Promise<T>
  selectedStoredSessionId?: null | string
  sessionStates?: Map<string, ClientSessionState>
}) {
  const ref = <T,>(value: T): MutableRefObject<T> => ({ current: value })

  const actions = useSessionActions({
    activeSessionId,
    activeSessionIdRef: ref<null | string>(activeSessionId),
    busyRef: ref(busy),
    creatingSessionRef: ref(false),
    ensureSessionState: () => ({}) as ClientSessionState,
    getRouteToken: () => 'token',
    getRoutedStoredSessionId: () => null,
    navigate: vi.fn() as never,
    requestGateway,
    resetViewSync: vi.fn(),
    routedSessionId: null,
    runtimeIdByStoredSessionIdRef: ref(new Map<string, string>()),
    selectedStoredSessionId,
    selectedStoredSessionIdRef: ref<null | string>(selectedStoredSessionId),
    sessionStateByRuntimeIdRef: ref(sessionStates ?? new Map<string, ClientSessionState>()),
    syncSessionStateToView: vi.fn(),
    updateSessionState: () => ({}) as ClientSessionState
  })

  useEffect(() => {
    onCurrentReady?.(actions.branchCurrentSession)
  }, [actions.branchCurrentSession, onCurrentReady])

  return null
}

beforeEach(() => {
  vi.clearAllMocks()
  clearNotifications()
  setSessions([])
  setMessages([])
})

afterEach(() => {
  cleanup()
  setSessions([])
  setMessages([])
})

describe('branching a running chat (HADESK-1042)', () => {
  // A running turn is not a refusal: the backend copies through the last completed turn, so the
  // busy flag must not short-circuit the branch with a "stop the turn" warning.
  it('branches a busy chat whole instead of warning about the running turn', async () => {
    const branchParams: Array<Record<string, unknown>> = []

    const requestGateway = vi.fn(async (method: string, params?: Record<string, unknown>) => {
      if (method === 'session.branch_whole') {
        branchParams.push(params ?? {})

        return {
          session_id: 'branch-runtime',
          stored_session_id: 'branch-stored',
          title: 'Branch',
          message_count: 2,
          messages_omitted: true,
          info: {}
        } as never
      }

      return {} as never
    })

    setSessions([storedSession({ id: 'stored-parent', message_count: 2 })])
    const messages: ChatMessage[] = [
      { id: 'q1', parts: [{ text: 'question one', type: 'text' }], role: 'user' },
      { id: 'a1', parts: [{ text: 'answer one', type: 'text' }], role: 'assistant' }
    ]

    setMessages(messages)
    let branchCurrentSession: ((messageId?: string, target?: BranchTarget) => Promise<boolean>) | null = null
    render(
      <BranchHarness
        activeSessionId="live-parent"
        busy
        onCurrentReady={branch => (branchCurrentSession = branch)}
        requestGateway={requestGateway}
        selectedStoredSessionId="stored-parent"
      />
    )
    await waitFor(() => expect(branchCurrentSession).not.toBeNull())

    await expect(branchCurrentSession!()).resolves.toBe(true)

    expect(requestGateway).toHaveBeenCalledWith('session.branch_whole', {
      session_id: 'live-parent',
      idempotency_key: expect.any(String)
    })
    expect($notifications.get().filter(notification => notification.kind === 'warning')).toHaveLength(0)
  })

  it('branches a busy tile from the clicked message without warning', async () => {
    const branchParams: Array<Record<string, unknown>> = []

    const requestGateway = vi.fn(async (method: string, params?: Record<string, unknown>) => {
      if (method === 'session.branch') {
        branchParams.push(params ?? {})

        return { session_id: 'branch-runtime', stored_session_id: 'branch-stored' } as never
      }

      return {} as never
    })

    const messages: ChatMessage[] = [
      { id: 'q1', parts: [{ text: 'question one', type: 'text' }], role: 'user' },
      { id: 'a1', parts: [{ sourceRowId: 41, text: 'answer one', type: 'text' }], role: 'assistant' },
      { id: 'q2', parts: [{ text: 'next question', type: 'text' }], role: 'user' }
    ]
    const state = { ...createClientSessionState(null), busy: true, cwd: '/repo', messages }

    setSessions([storedSession({ id: 'tile-stored', message_count: messages.length })])
    let branchCurrentSession: ((messageId?: string, target?: BranchTarget) => Promise<boolean>) | null = null
    render(
      <BranchHarness
        onCurrentReady={branch => (branchCurrentSession = branch)}
        requestGateway={requestGateway}
        sessionStates={new Map([['tile-runtime', state]])}
      />
    )
    await waitFor(() => expect(branchCurrentSession).not.toBeNull())

    await expect(
      branchCurrentSession!('a1', { runtimeId: 'tile-runtime', storedSessionId: 'tile-stored' })
    ).resolves.toBe(true)

    expect(branchParams).toContainEqual({
      session_id: 'tile-runtime',
      count: 2,
      through_message_id: 41,
      idempotency_key: expect.any(String)
    })
    expect($notifications.get().filter(notification => notification.kind === 'warning')).toHaveLength(0)
  })
})
