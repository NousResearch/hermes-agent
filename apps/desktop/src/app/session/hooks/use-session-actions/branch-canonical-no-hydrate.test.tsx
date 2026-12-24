import { cleanup, render, waitFor } from '@testing-library/react'
import type { MutableRefObject } from 'react'
import { useEffect } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { SessionInfo } from '@/hermes'
import { getAllSessionMessages, getLatestSessionMessages } from '@/hermes'
import type { ChatMessage } from '@/lib/chat-messages'
import { $connectionWires, recordConnectionWire } from '@/store/connection-wire'
import { $primaryGatewayRoute } from '@/store/gateway-primary-route'
import { $notifications, clearNotifications } from '@/store/notifications'
import { $sessions, setMessages, setSessions } from '@/store/session'

import type { ClientSessionState } from '../../../types'

import { branchCreateKey } from './branch-create-key'
import type { BranchLoadedSessionOptions } from './options'

import { useSessionActions } from '.'

vi.mock('@/hermes', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  deleteSession: vi.fn(),
  getAllSessionMessages: vi.fn(),
  getLatestSessionMessages: vi.fn(),
  getSession: vi.fn(),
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
    id: 'stored-2k',
    input_tokens: 0,
    is_active: false,
    last_active: 1,
    message_count: 2000,
    model: null,
    output_tokens: 0,
    preview: 'msg-1',
    source: 'desktop',
    started_at: 1,
    title: 'Long chat',
    tool_call_count: 0,
    ...overrides
  }
}

function build2kTranscript() {
  const persisted = Array.from({ length: 2000 }, (_, i) => {
    const rowId = i + 1

    return {
      content: rowId % 2 === 1 ? `user-${rowId} ${'u'.repeat(180)}` : `assistant-${rowId} ${'a'.repeat(180)}`,
      id: rowId,
      role: rowId % 2 === 1 ? ('user' as const) : ('assistant' as const),
      timestamp: rowId
    }
  })

  const chatMessages: ChatMessage[] = persisted.map(row => ({
    id: `m-${row.id}`,
    parts: [{ rowId: row.id, text: row.content, type: 'text' as const }],
    role: row.role,
    rowId: row.id
  }))

  return { chatMessages, persisted }
}

function Harness({
  onReady,
  requestGateway,
  updatedStates
}: {
  onReady: (branch: (options: BranchLoadedSessionOptions) => Promise<boolean>) => void
  requestGateway: <T>(method: string, params?: Record<string, unknown>) => Promise<T>
  updatedStates: Map<string, Partial<ClientSessionState>>
}) {
  const ref = <T,>(value: T): MutableRefObject<T> => ({ current: value })
  const states = ref(new Map<string, ClientSessionState>())

  const actions = useSessionActions({
    activeSessionId: 'rt-2k',
    activeSessionIdRef: ref<null | string>('rt-2k'),
    busyRef: ref(false),
    creatingSessionRef: ref(false),
    ensureSessionState: id => {
      const existing = states.current.get(id)

      if (existing) {
        return existing
      }
      const created = { messages: [] } as unknown as ClientSessionState
      states.current.set(id, created)

      return created
    },
    getRouteToken: () => 'tok',
    getRoutedStoredSessionId: () => null,
    navigate: vi.fn() as never,
    requestGateway,
    resetViewSync: vi.fn(),
    routedSessionId: null,
    runtimeIdByStoredSessionIdRef: ref(new Map<string, string>()),
    selectedStoredSessionId: 'stored-2k',
    selectedStoredSessionIdRef: ref<null | string>('stored-2k'),
    sessionStateByRuntimeIdRef: states,
    syncSessionStateToView: vi.fn(),
    updateSessionState: (id, updater) => {
      const prev = states.current.get(id) ?? ({ messages: [] } as unknown as ClientSessionState)
      const next = updater(prev)
      states.current.set(id, next)
      updatedStates.set(id, next)

      return next
    }
  })

  useEffect(() => {
    onReady(actions.branchLoadedSession)
  }, [actions.branchLoadedSession, onReady])

  return null
}

beforeEach(() => {
  vi.clearAllMocks()
  clearNotifications()
  $connectionWires.set({})
  $primaryGatewayRoute.set({ connectionId: 'local', mode: 'local' })
  setSessions([storedSession()])
  setMessages([])
  vi.mocked(getLatestSessionMessages).mockResolvedValue({
    has_more: true,
    messages: [],
    session_id: 'branch-child'
  } as never)
})

afterEach(() => {
  cleanup()
  $connectionWires.set({})
  $primaryGatewayRoute.set({ connectionId: null, mode: null })
  setSessions([])
  setMessages([])
})

describe('canonical message-level branch without getAllSessionMessages', () => {
  it('branches a 2,000-message chat by durable row id without calling getAllSessionMessages, matching legacy boundary', async () => {
    const { chatMessages, persisted } = build2kTranscript()
    const tailWindow = chatMessages.slice(1950) // rows 1951..2000
    vi.mocked(getAllSessionMessages).mockResolvedValue({
      messages: persisted,
      session_id: 'stored-2k'
    } as never)

    const calls: Array<Record<string, unknown>> = []
    const requestGateway = vi.fn(async (method: string, params?: Record<string, unknown>) => {
      if (method === 'session.branch') {
        calls.push(params ?? {})
        const through = Number(params?.through_message_id ?? params?.count ?? 0)

        return {
          message_count: through,
          session_id: `child-${through}`,
          stored_session_id: `child-${through}`,
          title: `Branch ${through}`
        } as never
      }

      return { messages: [], session_id: String(params?.session_id ?? 'child') } as never
    })

    const updatedStates = new Map<string, Partial<ClientSessionState>>()
    let branchLoaded!: (options: BranchLoadedSessionOptions) => Promise<boolean>
    render(
      <Harness onReady={fn => (branchLoaded = fn)} requestGateway={requestGateway} updatedStates={updatedStates} />
    )
    await waitFor(() => expect(branchLoaded).toBeTypeOf('function'))

    // 1) Legacy wire: still hydrates full 2,000-message chat for exact `count`.
    recordConnectionWire('local', 'legacy')
    await expect(
      branchLoaded({ messageId: 'm-1980', messages: tailWindow, runtimeId: 'rt-2k', storedSessionId: 'stored-2k' })
    ).resolves.toBe(true)
    expect(getAllSessionMessages).toHaveBeenCalledTimes(1)
    const legacyCall = calls.at(-1)!
    expect(legacyCall).toMatchObject({ count: 1980, through_message_id: 1980 })

    // 2) Canonical wire, live tail bubble: skips getAllSessionMessages, sends exact same through_message_id.
    vi.mocked(getAllSessionMessages).mockClear()
    recordConnectionWire('local', 'canonical')
    await expect(
      branchLoaded({ messageId: 'm-1980', messages: tailWindow, runtimeId: 'rt-2k', storedSessionId: 'stored-2k' })
    ).resolves.toBe(true)
    expect(getAllSessionMessages).not.toHaveBeenCalled()
    const canonicalCall = calls.at(-1)!
    expect(canonicalCall.through_message_id).toBe(legacyCall.through_message_id)
    expect(canonicalCall.through_message_id).toBe(1980)
    // Truncated tail seed does not poison child state with only 30 rows.
    expect(updatedStates.get('child-1980')?.messages).toEqual([])
    const childRow = $sessions.get().find(s => s.id === 'child-1980')
    expect(childRow?.fork_message_count).toBe(1980)

    // 3) Canonical wire, history page bubble (row 120, not in tailWindow): skips getAllSessionMessages.
    await expect(
      branchLoaded({
        historyRowId: 120,
        messageId: 'page-120',
        messages: tailWindow,
        runtimeId: 'rt-2k',
        storedSessionId: 'stored-2k'
      })
    ).resolves.toBe(true)
    expect(getAllSessionMessages).not.toHaveBeenCalled()
    expect(calls.at(-1)).toMatchObject({ count: 1, through_message_id: 120 })
    expect(updatedStates.get('child-120')?.messages).toEqual([])
    expect($sessions.get().find(s => s.id === 'child-120')?.fork_message_count).toBe(120)

    // Distinct historyRowIds yield distinct in-flight dedupe keys even when branchCount is 1.
    const baseKey = { branchCount: 1, branchMessages: [], parentStoredId: 'stored-2k', sourceSessionId: 'rt-2k' }
    expect(branchCreateKey({ ...baseKey, throughMessageId: 120 })).not.toBe(
      branchCreateKey({ ...baseKey, throughMessageId: 121 })
    )

    // 4) Canonical wire, unsettled bubble without durable rowId: falls back to getAllSessionMessages.
    const unsettled: ChatMessage[] = [
      ...tailWindow,
      { id: 'opt-1', parts: [{ text: 'optimistic', type: 'text' }], role: 'user' }
    ]
    await expect(
      branchLoaded({ messageId: 'opt-1', messages: unsettled, runtimeId: 'rt-2k', storedSessionId: 'stored-2k' })
    ).resolves.toBe(true)
    expect(getAllSessionMessages).toHaveBeenCalledTimes(1)

    // 5) Canonical history-page fork retry preserves through_message_id and idempotency key.
    clearNotifications()
    const origImpl = requestGateway.getMockImplementation()!
    requestGateway.mockImplementationOnce(async () => {
      throw new Error('temporary network blip')
    })
    await expect(
      branchLoaded({
        historyRowId: 120,
        messageId: 'page-120',
        messages: tailWindow,
        runtimeId: 'rt-2k',
        storedSessionId: 'stored-2k'
      })
    ).resolves.toBe(false)
    const retryAction = $notifications.get().at(-1)?.action
    expect(retryAction?.label).toBe('Retry')
    requestGateway.mockImplementation(origImpl)
    const callsBeforeRetry = calls.length
    retryAction?.onClick()
    await waitFor(() => expect(calls.length).toBe(callsBeforeRetry + 1))
    expect(calls.at(-1)).toMatchObject({ count: 1, through_message_id: 120 })
  })
})
