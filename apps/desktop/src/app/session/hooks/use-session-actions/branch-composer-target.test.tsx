// `/branch` typed in one of two side-by-side chats forks THAT chat. The two
// production hooks are mounted in the wiring.tsx shape: one app-wide
// useSessionActions whose branchCurrentSession feeds usePromptActions. The
// route primary is chat B (profile `bot`); the split tile is chat A (`default`).
import { act, cleanup, render, waitFor } from '@testing-library/react'
import type { MutableRefObject } from 'react'
import { useEffect } from 'react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { type SessionInfo } from '@/hermes'
import { createClientSessionState } from '@/lib/chat-runtime'
import { requestGatewayForAgent } from '@/store/gateway'
import { setSelectedStoredSessionId, setSessions } from '@/store/session'
import { $sessionTiles } from '@/store/session-states'

import type { ClientSessionState } from '../../../types'
import { usePromptActions } from '../use-prompt-actions'

import { useSessionActions } from './index'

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

vi.mock('@/store/gateway', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  requestGatewayForAgent: vi.fn(),
  requestGatewayForProfile: vi.fn(),
  retainGatewayForAgent: vi.fn(async () => () => undefined)
}))

vi.mock('@/components/pane-shell/tree/store', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  noteActiveTreeGroup: vi.fn(),
  revealTreePane: vi.fn()
}))

function row(id: string, profile: string): SessionInfo {
  return {
    connection_id: 'local',
    ended_at: null,
    id,
    input_tokens: 0,
    is_active: true,
    last_active: 1,
    message_count: 4,
    model: null,
    output_tokens: 0,
    preview: null,
    profile,
    source: 'desktop',
    started_at: 1,
    title: id,
    tool_call_count: 0
  }
}

type ExecuteSlash = ReturnType<typeof usePromptActions>['executeSlashCommand']

function TwoPaneHarness({ onReady }: { onReady: (execute: ExecuteSlash) => void }) {
  const ref = <T,>(value: T): MutableRefObject<T> => ({ current: value })
  // The route primary (right pane) is chat B.
  const activeSessionIdRef = ref<string | null>('live-B')
  const selectedStoredSessionIdRef = ref<string | null>('stored-B')
  const tileState = { ...createClientSessionState('stored-A'), cwd: '/work/a' }

  const sessionStateByRuntimeIdRef = ref(
    new Map<string, ClientSessionState>([
      ['live-B', createClientSessionState('stored-B')],
      ['rt-A', tileState]
    ])
  )

  const requestGateway = vi.fn(async () => ({}) as never)

  const sessions = useSessionActions({
    activeSessionId: 'live-B',
    activeSessionIdRef,
    busyRef: ref(false),
    creatingSessionRef: ref(false),
    ensureSessionState: () => ({}) as ClientSessionState,
    getRouteToken: () => 'token',
    getRoutedStoredSessionId: () => 'stored-B',
    navigate: vi.fn() as never,
    requestGateway,
    resetViewSync: vi.fn(),
    routedSessionId: 'stored-B',
    runtimeIdByStoredSessionIdRef: ref(
      new Map([
        ['stored-B', 'live-B'],
        ['stored-A', 'rt-A']
      ])
    ),
    selectedStoredSessionId: 'stored-B',
    selectedStoredSessionIdRef,
    sessionStateByRuntimeIdRef,
    syncSessionStateToView: vi.fn(),
    updateSessionState: () => ({}) as ClientSessionState
  })

  const prompt = usePromptActions({
    activeSessionId: 'live-B',
    activeSessionIdRef,
    branchCurrentSession: target => sessions.branchCurrentSession(undefined, target),
    busyRef: ref(false),
    createBackendSessionForSend: async () => null,
    getRoutedStoredSessionId: () => 'stored-B',
    getRuntimeIdForStoredSession: id => (id === 'stored-A' ? 'rt-A' : id === 'stored-B' ? 'live-B' : null),
    getRouteToken: () => 'token',
    handleSkinCommand: () => '',
    openMemoryGraph: () => undefined,
    openPickedSession: () => undefined,
    refreshSessions: async () => undefined,
    requestGateway,
    resumeStoredSession: () => undefined,
    runtimeIdByStoredSessionIdRef: ref(new Map()),
    selectedStoredSessionIdRef,
    startFreshSessionDraft: () => undefined,
    sttEnabled: false,
    updateSessionState: (_id, updater) => updater(createClientSessionState(null))
  })

  useEffect(() => {
    onReady(prompt.executeSlashCommand)
  }, [onReady, prompt.executeSlashCommand])

  return null
}

function branchCalls() {
  return vi
    .mocked(requestGatewayForAgent)
    .mock.calls.filter(([, , method]) => method === 'session.branch_whole' || method === 'session.branch')
    .map(([connectionId, profile, , params]) => ({
      connectionId,
      profile,
      session_id: (params as Record<string, unknown>).session_id
    }))
}

describe('/branch from a split pane', () => {
  afterEach(() => {
    cleanup()
    setSessions([])
    $sessionTiles.set([])
    setSelectedStoredSessionId(null)
    vi.mocked(requestGatewayForAgent).mockReset()
  })

  function mount() {
    setSessions([row('stored-B', 'bot'), row('stored-A', 'default')])
    vi.mocked(requestGatewayForAgent).mockImplementation((async (_c: string, _p: string, method: string) =>
      method.startsWith('session.branch')
        ? {
            session_id: 'child-rt',
            stored_session_id: 'child-stored',
            title: 'A #2',
            message_count: 4
          }
        : {}) as never)

    let execute: ExecuteSlash | null = null
    render(<TwoPaneHarness onReady={fn => (execute = fn)} />)

    return async () => {
      await waitFor(() => expect(execute).not.toBeNull())

      return execute!
    }
  }

  it("forks the tile's chat in the tile's profile, not the route primary", async () => {
    const execute = await mount()()

    await act(async () => {
      await execute('/branch', { sessionId: 'rt-A' })
    })

    expect(branchCalls()).toEqual([{ connectionId: 'local', profile: 'default', session_id: 'rt-A' }])
  })

  // The same stored id exists on this machine AND a remote one; the tile shows
  // the remote copy. The fork must go to the tile's machine, not to whichever
  // gateway the cached local row names.
  it("sends the fork to the tile's own machine when another machine shares the chat id", async () => {
    $sessionTiles.set([
      {
        ownerRoute: { connectionId: 'remote-box', mode: 'remote', profile: 'default' },
        runtimeId: 'rt-A',
        storedSessionId: 'stored-A'
      }
    ])
    const execute = await mount()()

    await act(async () => {
      await execute('/branch', { sessionId: 'rt-A' })
    })

    expect(branchCalls()).toEqual([{ connectionId: 'remote-box', profile: 'default', session_id: 'rt-A' }])
  })

  it('still forks the route primary when its own composer sends /branch', async () => {
    const execute = await mount()()

    await act(async () => {
      await execute('/branch')
    })

    expect(branchCalls()).toEqual([{ connectionId: 'local', profile: 'bot', session_id: 'live-B' }])
  })
})
