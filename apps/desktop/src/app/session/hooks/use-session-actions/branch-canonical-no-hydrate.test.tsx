import { cleanup, render, waitFor } from '@testing-library/react'
import type { MutableRefObject } from 'react'
import { useEffect } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { shouldResumeSessionTile } from '@/app/chat/session-tile'
import type { SessionInfo } from '@/hermes'
import { getAllSessionMessages, getLatestSessionMessages } from '@/hermes'
import { type ChatMessage, toChatMessages } from '@/lib/chat-messages'
import { $connectionWires, recordConnectionWire } from '@/store/connection-wire'
import { $primaryGatewayRoute } from '@/store/gateway-primary-route'
import { $notifications, clearNotifications } from '@/store/notifications'
import { $sessions, setMessages, setSessions } from '@/store/session'
import { $sessionTiles } from '@/store/session-states'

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

  return { chatMessages: toChatMessages(persisted), persisted }
}

function Harness({
  busy = false,
  onReady,
  requestGateway,
  selectedStoredRef,
  updatedStates
}: {
  busy?: boolean
  onReady: (branch: (options: BranchLoadedSessionOptions) => Promise<boolean>) => void
  requestGateway: <T>(method: string, params?: Record<string, unknown>) => Promise<T>
  selectedStoredRef: MutableRefObject<null | string>
  updatedStates: Map<string, Partial<ClientSessionState>>
}) {
  const ref = <T,>(value: T): MutableRefObject<T> => ({ current: value })
  const states = ref(
    new Map<string, ClientSessionState>([['rt-2k', { awaitingResponse: false, busy, messages: [] } as never]])
  )

  const actions = useSessionActions({
    activeSessionId: 'rt-2k',
    activeSessionIdRef: ref<null | string>('rt-2k'),
    busyRef: ref(busy),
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
    selectedStoredSessionId: selectedStoredRef.current,
    selectedStoredSessionIdRef: selectedStoredRef,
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

function makeGatewayMock(calls: Array<Record<string, unknown>>) {
  return vi.fn(async (method: string, params?: Record<string, unknown>) => {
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
}

async function mountHarness(opts: { busy?: boolean; selectedStored?: null | string } = {}) {
  const calls: Array<Record<string, unknown>> = []
  const requestGateway = makeGatewayMock(calls)
  const updatedStates = new Map<string, Partial<ClientSessionState>>()
  const selectedStoredRef: MutableRefObject<null | string> = {
    current: opts.selectedStored === undefined ? 'stored-2k' : opts.selectedStored
  }
  let branchLoaded!: (options: BranchLoadedSessionOptions) => Promise<boolean>

  render(
    <Harness
      busy={opts.busy}
      onReady={fn => (branchLoaded = fn)}
      requestGateway={requestGateway}
      selectedStoredRef={selectedStoredRef}
      updatedStates={updatedStates}
    />
  )
  await waitFor(() => expect(branchLoaded).toBeTypeOf('function'))

  return { branchLoaded, calls, requestGateway, selectedStoredRef, updatedStates }
}

beforeEach(() => {
  vi.clearAllMocks()
  clearNotifications()
  $connectionWires.set({})
  $primaryGatewayRoute.set({ connectionId: 'local', mode: 'local' })
  $sessionTiles.set([])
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
  $sessionTiles.set([])
  setSessions([])
  setMessages([])
})

describe('canonical message-level branch without getAllSessionMessages', () => {
  it('skips getAllSessionMessages for complete REST-hydrated assistant/user bubbles and tool turns in main pane, matching legacy boundary', async () => {
    const { chatMessages, persisted } = build2kTranscript()
    const tailWindow = chatMessages.slice(1950) // rows 1951..2000
    const target1980 = chatMessages.find(m => m.rowId === 1980)!
    const target2000 = chatMessages.at(-1)!
    const targetUser = chatMessages.find(m => m.rowId === 1999)!
    expect(target2000.durableComplete).toBe(true)

    vi.mocked(getAllSessionMessages).mockResolvedValue({ messages: persisted, session_id: 'stored-2k' } as never)
    const { branchLoaded, calls, requestGateway, selectedStoredRef, updatedStates } = await mountHarness()

    // Legacy wire: still hydrates full 2,000-message chat.
    recordConnectionWire('local', 'legacy')
    await expect(
      branchLoaded({ messageId: target1980.id, messages: tailWindow, runtimeId: 'rt-2k', storedSessionId: 'stored-2k' })
    ).resolves.toBe(true)
    expect(getAllSessionMessages).toHaveBeenCalledTimes(1)
    const legacyCall = calls.at(-1)!
    expect(legacyCall).toMatchObject({ count: 1980, through_message_id: 1980 })

    // Canonical wire, last finished REST-hydrated assistant bubble in main pane: skips hydration.
    selectedStoredRef.current = 'stored-2k'
    vi.mocked(getAllSessionMessages).mockClear()
    recordConnectionWire('local', 'canonical')
    await expect(
      branchLoaded({ messageId: target2000.id, messages: tailWindow, runtimeId: 'rt-2k', storedSessionId: 'stored-2k' })
    ).resolves.toBe(true)
    expect(getAllSessionMessages).not.toHaveBeenCalled()
    expect(calls.at(-1)?.through_message_id).toBe(2000)
    expect(updatedStates.get('child-2000')?.messages).toEqual([])
    expect($sessions.get().find(s => s.id === 'child-2000')?.fork_message_count).toBe(2000)

    // User bubble with durable rowId: skips hydration.
    selectedStoredRef.current = 'stored-2k'
    await expect(
      branchLoaded({ messageId: targetUser.id, messages: tailWindow, runtimeId: 'rt-2k', storedSessionId: 'stored-2k' })
    ).resolves.toBe(true)
    expect(getAllSessionMessages).not.toHaveBeenCalled()
    expect(calls.at(-1)?.through_message_id).toBe(1999)

    // Folded multi-row REST-hydrated tool turn (row 10 tool_call, 11 tool, 12 final text): skips and sends 12.
    selectedStoredRef.current = 'stored-2k'
    const toolRows = [
      { content: 'ask', id: 9, role: 'user' as const, timestamp: 9 },
      {
        content: 'checking',
        id: 10,
        role: 'assistant' as const,
        timestamp: 10,
        tool_calls: [{ function: { arguments: '{}', name: 'read_file' }, id: 'tc-1' }]
      },
      { content: 'ok', id: 11, role: 'tool' as const, timestamp: 11, tool_call_id: 'tc-1' },
      { content: 'final answer', id: 12, role: 'assistant' as const, timestamp: 12 }
    ]
    const hydratedTool = toChatMessages(toolRows)
    const assistantTool = hydratedTool.find(m => m.role === 'assistant')!
    await expect(
      branchLoaded({
        messageId: assistantTool.id,
        messages: hydratedTool,
        runtimeId: 'rt-2k',
        storedSessionId: 'stored-2k'
      })
    ).resolves.toBe(true)
    expect(getAllSessionMessages).not.toHaveBeenCalled()
    expect(calls.at(-1)?.through_message_id).toBe(12)

    // Retry on a failed canonical fork preserves through_message_id and idempotency key.
    selectedStoredRef.current = 'stored-2k'
    clearNotifications()
    const origImpl = requestGateway.getMockImplementation()!
    requestGateway.mockImplementationOnce(async () => {
      throw new Error('temporary network blip')
    })
    await expect(
      branchLoaded({ messageId: target1980.id, messages: tailWindow, runtimeId: 'rt-2k', storedSessionId: 'stored-2k' })
    ).resolves.toBe(false)
    const retryAction = $notifications.get().at(-1)?.action
    expect(retryAction?.label).toBe('Retry')
    requestGateway.mockImplementation(origImpl)
    const beforeRetry = calls.length
    retryAction?.onClick()
    await waitFor(() => expect(calls.length).toBe(beforeRetry + 1))
    expect(calls.at(-1)?.through_message_id).toBe(1980)

    // Distinct throughMessageIds produce distinct in-flight dedupe keys.
    const baseKey = { branchCount: 1, branchMessages: [], parentStoredId: 'stored-2k', sourceSessionId: 'rt-2k' }
    expect(branchCreateKey({ ...baseKey, throughMessageId: 120 })).not.toBe(
      branchCreateKey({ ...baseKey, throughMessageId: 121 })
    )
  })

  it('skips getAllSessionMessages for a complete live-streamed assistant bubble with matching persistedTurn receipt', async () => {
    recordConnectionWire('local', 'canonical')
    const { branchLoaded, calls } = await mountHarness()
    const liveMessages: ChatMessage[] = [
      { id: 'u-9', parts: [{ text: 'ask', type: 'text' }], role: 'user', rowId: 9 },
      {
        durableComplete: true,
        id: 'assistant-stream-1',
        parts: [
          { argsText: '{}', name: 'read_file', status: 'complete', toolCallId: 'tc-1', type: 'tool-call' } as never,
          { sourceRowId: 13, text: 'done', type: 'text' }
        ],
        pending: false,
        persistedTurn: { complete: true, final_assistant_row_id: 13, row_ids: [9, 10, 11, 12, 13] },
        role: 'assistant',
        rowId: 10
      }
    ]
    await expect(
      branchLoaded({
        messageId: 'assistant-stream-1',
        messages: liveMessages,
        runtimeId: 'rt-2k',
        storedSessionId: 'stored-2k'
      })
    ).resolves.toBe(true)
    expect(getAllSessionMessages).not.toHaveBeenCalled()
    expect(calls.at(-1)?.through_message_id).toBe(13)
  })

  it('falls back to getAllSessionMessages for a history page ending mid-tool-turn (keeps final answer row 122)', async () => {
    recordConnectionWire('local', 'canonical')
    const fullTurn = [
      { content: 'ask', id: 119, role: 'user' as const, timestamp: 119 },
      {
        content: 'running tool',
        id: 120,
        role: 'assistant' as const,
        timestamp: 120,
        tool_calls: [{ function: { arguments: '{}', name: 'read_file' }, id: 'tc-120' }]
      },
      { content: 'tool out', id: 121, role: 'tool' as const, timestamp: 121, tool_call_id: 'tc-120' },
      { content: 'final answer', id: 122, role: 'assistant' as const, timestamp: 122 }
    ]
    vi.mocked(getAllSessionMessages).mockResolvedValue({ messages: fullTurn, session_id: 'stored-2k' } as never)
    const { branchLoaded, calls } = await mountHarness()

    await expect(
      branchLoaded({
        historyRowId: 120,
        messageId: 'page-120',
        messages: [],
        runtimeId: 'rt-2k',
        storedSessionId: 'stored-2k'
      })
    ).resolves.toBe(true)
    expect(getAllSessionMessages).toHaveBeenCalledTimes(1)
    expect(calls.at(-1)?.through_message_id).toBe(122)
  })

  it('falls back to getAllSessionMessages for a live bubble with early reaction rowId and missing final_assistant_row_id or incomplete state', async () => {
    recordConnectionWire('local', 'canonical')
    const fullRows = [
      { content: 'ask', id: 9, role: 'user' as const, timestamp: 9 },
      {
        content: 'step',
        id: 10,
        role: 'assistant' as const,
        timestamp: 10,
        tool_calls: [{ function: { arguments: '{}', name: 'terminal' }, id: 'tc-10' }]
      },
      { content: 'out', id: 11, role: 'tool' as const, timestamp: 11, tool_call_id: 'tc-10' },
      { content: 'final', id: 13, role: 'assistant' as const, timestamp: 13 }
    ]
    vi.mocked(getAllSessionMessages).mockResolvedValue({ messages: fullRows, session_id: 'stored-2k' } as never)
    const { branchLoaded, calls, selectedStoredRef } = await mountHarness()

    const cases: Array<{ label: string; bubble: ChatMessage }> = [
      {
        label: 'reaction stamped rowId=10, complete receipt missing final_assistant_row_id',
        bubble: {
          durableComplete: true,
          id: 'assistant-stream-react',
          parts: [{ text: 'final', type: 'text' }],
          pending: false,
          persistedTurn: { complete: true, final_assistant_row_id: null, row_ids: [9, 10, 11, 13] },
          role: 'assistant',
          rowId: 10
        }
      },
      {
        label: 'reaction stamped rowId=10, earlier backfill sourceRowId=10, final_assistant_row_id missing',
        bubble: {
          durableComplete: true,
          id: 'assistant-stream-backfill',
          parts: [
            { argsText: '{}', name: 'terminal', status: 'complete', toolCallId: 'tc-10', type: 'tool-call' } as never,
            { sourceRowId: 10, text: 'step', type: 'text' }
          ],
          pending: false,
          persistedTurn: { complete: true, final_assistant_row_id: null, row_ids: [9, 10, 11, 13] },
          role: 'assistant',
          rowId: 10
        }
      },
      {
        label: 'reaction stamped rowId=10, persistedTurn absent (durableComplete=false)',
        bubble: {
          durableComplete: false,
          id: 'assistant-stream-no-receipt',
          parts: [{ text: 'final', type: 'text' }],
          pending: false,
          role: 'assistant',
          rowId: 10
        }
      },
      {
        label: 'persistedTurn.complete is false',
        bubble: {
          durableComplete: false,
          id: 'assistant-stream-inc',
          parts: [{ sourceRowId: 10, text: 'partial', type: 'text' }],
          pending: false,
          persistedTurn: { complete: false, final_assistant_row_id: 10, row_ids: [9, 10] },
          role: 'assistant',
          rowId: 10
        }
      },
      {
        label: 'running (pending=true)',
        bubble: {
          durableComplete: true,
          id: 'assistant-stream-run',
          parts: [{ sourceRowId: 10, text: 'partial', type: 'text' }],
          pending: true,
          role: 'assistant',
          rowId: 10
        }
      },
      {
        label: 'missing durableComplete and persistedTurn on live bubble',
        bubble: {
          id: 'assistant-stream-unknown',
          parts: [{ sourceRowId: 10, text: 'partial', type: 'text' }],
          role: 'assistant',
          rowId: 10
        }
      },
      {
        label: 'REST-hydrated bubble with trailing tool call (durableComplete=false)',
        bubble: {
          durableComplete: false,
          id: 'stored-10',
          parts: [
            { sourceRowId: 10, text: 'step', type: 'text' },
            { argsText: '{}', name: 'terminal', status: 'complete', toolCallId: 'tc-10', type: 'tool-call' } as never
          ],
          role: 'assistant',
          rowId: 10
        }
      }
    ]

    for (const { bubble, label } of cases) {
      selectedStoredRef.current = 'stored-2k'
      vi.mocked(getAllSessionMessages).mockClear()
      await expect(
        branchLoaded({
          messageId: bubble.id,
          messages: [{ id: 'u-9', parts: [{ text: 'ask', type: 'text' }], role: 'user', rowId: 9 }, bubble],
          runtimeId: 'rt-2k',
          storedSessionId: 'stored-2k'
        }),
        label
      ).resolves.toBe(true)
      expect(getAllSessionMessages, label).toHaveBeenCalledTimes(1)
      expect(calls.at(-1)?.through_message_id, label).toBe(13)
    }
  })

  it('falls back to getAllSessionMessages when forking from a tile while another chat is in the main pane', async () => {
    recordConnectionWire('local', 'canonical')
    const { chatMessages, persisted } = build2kTranscript()
    const tailWindow = chatMessages.slice(1950)
    const target1980 = chatMessages.find(m => m.rowId === 1980)!
    vi.mocked(getAllSessionMessages).mockResolvedValue({ messages: persisted, session_id: 'stored-2k' } as never)

    const { branchLoaded, calls, updatedStates } = await mountHarness({ selectedStored: 'other-main-chat' })
    await expect(
      branchLoaded({ messageId: target1980.id, messages: tailWindow, runtimeId: 'rt-2k', storedSessionId: 'stored-2k' })
    ).resolves.toBe(true)
    expect(getAllSessionMessages).toHaveBeenCalledTimes(1)
    expect(calls.at(-1)).toMatchObject({ count: 1980, through_message_id: 1980 })
    // Tile receives the populated full seed, never [].
    expect(updatedStates.get('child-1980')?.messages?.length).toBe(1980)
  })

  it('leaves tile runtimeId unbound if user switches main pane away mid-RPC so the tile resumes instead of showing empty', async () => {
    recordConnectionWire('local', 'canonical')
    const { chatMessages } = build2kTranscript()
    const tailWindow = chatMessages.slice(1950)
    const target1980 = chatMessages.find(m => m.rowId === 1980)!

    const { branchLoaded, requestGateway, selectedStoredRef, updatedStates } = await mountHarness({
      selectedStored: 'stored-2k'
    })
    const origImpl = requestGateway.getMockImplementation()!
    requestGateway.mockImplementationOnce(async (method, params) => {
      // User switches main pane to another chat while session.branch is in flight.
      selectedStoredRef.current = 'other-main-chat'
      return origImpl(method, params)
    })

    await expect(
      branchLoaded({ messageId: target1980.id, messages: tailWindow, runtimeId: 'rt-2k', storedSessionId: 'stored-2k' })
    ).resolves.toBe(true)
    expect(getAllSessionMessages).not.toHaveBeenCalled()
    expect(updatedStates.get('child-1980')?.messages).toEqual([])
    const tile = $sessionTiles.get().find(t => t.storedSessionId === 'child-1980')
    expect(tile?.runtimeId ?? null).toBeNull()
    expect(
      shouldResumeSessionTile({
        gatewayOpen: true,
        removalPending: false,
        resuming: false,
        runtimeId: tile?.runtimeId,
        tileError: undefined
      })
    ).toBe(true)
  })
})
