import { useStore } from '@nanostores/react'
import { act, cleanup, render, renderHook, screen } from '@testing-library/react'
import { atom } from 'nanostores'
import { useRef } from 'react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { SimplifiedSessionList } from '@/app/chat/sidebar/simplified-session-list'
import { StableNavigateProvider } from '@/app/stable-navigate'
import { RootTooltipProvider } from '@/components/ui/tooltip'
import { getLatestSessionMessages } from '@/hermes'
import { type ChatMessage, chatMessageText } from '@/lib/chat-messages'
import { resetInFlightTurnJournalStateForTests } from '@/lib/inflight-turn-journal'
import { $activeGatewayProfile } from '@/store/profile'
import { _resetRemoteLaunchForTests, installRemoteLaunchBoot, onRemoteLaunchLiveSessions } from '@/store/remote-launch'
import {
  $activeSessionId,
  $busy,
  $connection,
  $gatewayState,
  $messages,
  $selectedStoredSessionId,
  _resetSessionOwnerHintsForTests,
  setActiveSessionId,
  setAwaitingResponse,
  setBusy,
  setMessages,
  setSelectedStoredSessionId,
  setSessions
} from '@/store/session'
import { clearAllSessionStates } from '@/store/session-states'
import { makeSessionInfo } from '@/test/session-info'

import { useSessionActions } from './use-session-actions'
import { createPersistedDisplayTranscriptProvenance } from './use-session-actions/transcript-provenance'
import { useSessionStateCache } from './use-session-state-cache'

vi.mock('@/hermes', async original => ({
  ...(await original<Record<string, unknown>>()),
  getLatestSessionMessages: vi.fn()
}))
vi.mock('@/store/profile', async original => ({
  ...(await original<Record<string, unknown>>()),
  ensureGatewayProfile: vi.fn().mockResolvedValue(undefined),
  gatewayAgentReady: vi.fn(() => true)
}))

// Two loaded chats, the gateway in front, and a window whose next frame never comes: whatever a switch
// leaves to that frame stays undone, so the old chat's messages under the new chat's id stay visible.
type Chat = 'a' | 'b'

const row = (chat: Chat, rowId: number, role: ChatMessage['role'], text: string): ChatMessage => ({
  id: `${chat}-${rowId}`,
  parts: [{ type: 'text', text }],
  role,
  rowId,
  timestamp: rowId
})

const rows = (chat: Chat, busy: boolean): ChatMessage[] => [
  row(chat, 10, 'user', `${chat} question`),
  busy
    ? {
        id: `assistant-stream-${chat}`,
        parts: [{ type: 'text', text: `${chat} partial` }],
        pending: true,
        role: 'assistant'
      }
    : row(chat, 11, 'assistant', `${chat} answer`)
]

const connectionId = 'conn-a'
let routed = 'a'

function mount(
  busy: Record<Chat, boolean>,
  scope: Parameters<typeof createPersistedDisplayTranscriptProvenance>[0]['scope'] = 'default'
) {
  const requestGateway = vi.fn(async (method: string, params?: { session_id?: string }) => {
    const chat = params?.session_id?.slice(-1) as Chat

    return method === 'session.activate'
      ? {
          info: {},
          inflight: busy[chat] ? { assistant: `${chat} partial`, streaming: true, user: `${chat} question` } : null,
          message_count: 1,
          messages: [],
          messages_omitted: true,
          resumed: chat,
          running: busy[chat],
          session_id: `runtime-${chat}`,
          session_key: chat
        }
      : {}
  })

  const { result } = renderHook(() => {
    const busyRef = useRef(false)

    const cache = useSessionStateCache({
      activeSessionId: null,
      busyRef,
      selectedStoredSessionId: null,
      setAwaitingResponse,
      setBusy,
      setMessages
    })

    const actions = useSessionActions({
      ...cache,
      activeSessionId: null,
      busyRef,
      creatingSessionRef: useRef(false),
      getRouteToken: () => routed,
      getRoutedStoredSessionId: () => routed,
      navigate: vi.fn(),
      requestGateway: requestGateway as never,
      routedSessionId: null,
      selectedStoredSessionId: null
    })

    return { actions, cache }
  })

  act(() => {
    for (const chat of ['a', 'b'] as const) {
      result.current.cache.updateSessionState(
        `runtime-${chat}`,
        state => ({
          ...state,
          busy: busy[chat],
          messages: rows(chat, busy[chat]),
          streamId: busy[chat] ? `assistant-stream-${chat}` : null,
          transcriptProvenance: createPersistedDisplayTranscriptProvenance({
            lineageRootId: null,
            scope,
            storedSessionId: chat
          }),
          turnLive: busy[chat]
        }),
        chat
      )
    }

    // Chat A is the one on screen.
    setSelectedStoredSessionId('a')
    result.current.cache.selectedStoredSessionIdRef.current = 'a'
    setActiveSessionId('runtime-a')
    result.current.cache.activeSessionIdRef.current = 'runtime-a'
    setMessages(rows('a', busy.a))
    setBusy(busy.a)
  })

  const open = (chat: Chat) => {
    routed = chat

    return result.current.actions.resumeSession(chat, true)
  }

  return { cache: result.current.cache, open }
}

const onScreen = () => $messages.get().map(chatMessageText)

beforeEach(() => {
  vi.stubGlobal('requestAnimationFrame', () => 1)
  vi.stubGlobal('cancelAnimationFrame', () => undefined)
  localStorage.clear()
  clearAllSessionStates()
  resetInFlightTurnJournalStateForTests()
  _resetSessionOwnerHintsForTests()
  $activeGatewayProfile.set('default')
  setSessions([makeSessionInfo({ id: 'a', profile: 'default' }), makeSessionInfo({ id: 'b', profile: 'default' })])
  // The saved page never arrives: only the cached chat can be on screen.
  vi.mocked(getLatestSessionMessages).mockReturnValue(new Promise(() => undefined))
})

afterEach(() => {
  cleanup()
  _resetRemoteLaunchForTests()
  delete (window as unknown as Record<string, unknown>).hermesDesktop
  clearAllSessionStates()
  resetInFlightTurnJournalStateForTests()
  localStorage.clear()
  $connection.set(null)
  $gatewayState.set('idle')
  setSessions([])
  setMessages([])
  setBusy(false)
  setActiveSessionId(null)
  setSelectedStoredSessionId(null)
  vi.unstubAllGlobals()
})

it.each([
  { a: false, b: false },
  { a: false, b: true },
  { a: true, b: false },
  { a: true, b: true }
])('shows each chat with its own messages from A to B and back in one frame (busy: %o)', async busy => {
  const { open } = mount(busy)
  const seen: unknown[] = []
  const stop = $activeSessionId.listen(id => seen.push([id, onScreen(), $busy.get()]))
  const own = (chat: Chat) => rows(chat, busy[chat]).map(chatMessageText)

  await act(async () => {
    void open('b')
    seen.push([$activeSessionId.get(), onScreen(), $busy.get()])
    void open('a')
    seen.push([$activeSessionId.get(), onScreen(), $busy.get()])
  })
  stop()

  const b = ['runtime-b', own('b'), busy.b]
  const a = ['runtime-a', own('a'), busy.a]
  expect(seen).toEqual([b, b, a, a])
  expect([$activeSessionId.get(), onScreen(), $busy.get()]).toEqual(a)
})

it('saves the messages of the chat just opened when the window closes', async () => {
  $connection.set({ baseUrl: 'https://r.example', connectionId, mode: 'remote' } as never)
  $gatewayState.set('open')
  setSessions([
    makeSessionInfo({ connection_id: connectionId, id: 'a', profile: 'default' }),
    makeSessionInfo({ connection_id: connectionId, id: 'b', profile: 'default' })
  ])
  ;(window as unknown as Record<string, unknown>).hermesDesktop = {
    remoteLaunch: {
      authMode: 'token',
      baseUrl: 'https://r.example',
      connectionId,
      identityFingerprint: 'token:aaa',
      profile: 'default',
      remoteKind: 'url'
    }
  }
  const { open } = mount({ a: false, b: true }, { connectionId, profile: 'default' })
  installRemoteLaunchBoot(atom({ error: null as null | string, phase: 'init' }))
  onRemoteLaunchLiveSessions()

  act(() => {
    void open('b').catch(() => undefined)
    window.dispatchEvent(new Event('pagehide'))
  })

  const saved = JSON.parse(localStorage.getItem('hermes-desktop-remote-launch-picture-v1')!)
  expect(saved.lastSessionId).toBe('b')
  expect(saved.lastMessages.map(chatMessageText)).toEqual(['b question', 'b partial'])
})

it('keeps the reply of the chat left out of a chat opened twice', async () => {
  const { cache, open } = mount({ a: true, b: true })

  await act(async () => {
    void open('b')
    void open('b')
  })

  const cached = cache.sessionStateByRuntimeIdRef.current.get('runtime-b')!.messages.map(chatMessageText)
  expect(cached).toEqual(['b question', 'b partial'])
  expect(onScreen()).toEqual(['b question', 'b partial'])
})

it('names the opened branch by its own prompt', () => {
  const parent = makeSessionInfo({ id: 'parent', profile: 'default', title: 'Auth flow' })

  const branch = makeSessionInfo({
    _branched_from: 'parent',
    id: 'b',
    parent_session_id: 'parent',
    profile: 'default',
    started_at: 1,
    title: 'Auth flow #2',
    title_source: 'derived'
  })

  const { open } = mount({ a: false, b: true })

  function Sidebar() {
    return (
      <SimplifiedSessionList
        activeSessionId={useStore($selectedStoredSessionId)}
        ambiguousIds={new Set()}
        onArchiveSession={vi.fn()}
        onBranchSession={vi.fn()}
        onDeleteSession={vi.fn()}
        onResumeSession={vi.fn()}
        onUpdate={vi.fn()}
        pinnedIds={new Set()}
        sessions={[parent, branch]}
      />
    )
  }

  render(
    <MemoryRouter>
      <StableNavigateProvider>
        <RootTooltipProvider>
          <Sidebar />
        </RootTooltipProvider>
      </StableNavigateProvider>
    </MemoryRouter>
  )

  act(() => void open('b'))

  expect(screen.getByRole('button', { name: /branch of Auth flow/ }).getAttribute('aria-label')).toMatch(/^b question,/)
})
