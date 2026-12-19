// @vitest-environment jsdom
import { renderHook } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { reasoningEffortPending } from '@/app/chat/session-view'
import type { ClientSessionState } from '@/app/types'
import type * as HermesModule from '@/hermes'
import { textPart, toChatMessages } from '@/lib/chat-messages'
import { createClientSessionState } from '@/lib/chat-runtime'
import { clearSessionDraft, stashSessionDraft, takeSessionDraft } from '@/store/composer'
import {
  __resetTrackedDesktopChatSessionsForTests,
  dispatchNativeNotification,
  setNativeNotifyEnabled,
  setNativeNotifyKind
} from '@/store/native-notifications'
import { $notifications } from '@/store/notifications'
import { __resetNativeNotifyBaselineForTests } from '@/store/notify-baseline'
import { $cronRunReadOnlyVerdicts, recordCronRunVerdict } from '@/store/read-only-transcript'
import { $releasedTranscripts, clearTranscriptReleased, markTranscriptReleased } from '@/store/released-transcripts'
import { $activeSessionId, setSessionOwnerHint, setSessions } from '@/store/session'
import { $sessionTiles, sessionTileDelegate } from '@/store/session-states'
import type { SessionInfo } from '@/types/hermes'

import { beginModelPick, modelPickKey, settleModelPick } from '../../session/hooks/model-pick-ledger'
import {
  clearSingleFlightSessionResumeState,
  singleFlightSessionResume
} from '../../session/hooks/use-prompt-actions/single-flight-resume'

import { useSessionTileDelegate } from './use-session-tile-delegate'

vi.mock('@/hermes', async importActual => ({
  ...(await importActual<typeof HermesModule>()),
  getLatestSessionMessages: vi.fn(async () => ({ messages: [], session_id: '' })),
  getOlderSessionMessages: vi.fn(async () => ({ messages: [], session_id: '' })),
  getSession: vi.fn()
}))
const noteSentMessage = vi.hoisted(() => vi.fn())

vi.mock('@/store/ia-first-result', () => ({ noteSentMessage }))
vi.mock('@/store/confirm', () => ({ confirm: vi.fn(async () => false) }))
vi.mock('@/store/gateway', async importActual => ({
  ...(await importActual<Record<string, unknown>>()),
  requestGatewayForAgent: vi.fn(),
  requestGatewayForProfile: vi.fn()
}))

const { getLatestSessionMessages, getOlderSessionMessages, getSession, PROMPT_SUBMIT_REQUEST_TIMEOUT_MS } =
  await import('@/hermes')
const { requestGatewayForAgent, requestGatewayForProfile } = await import('@/store/gateway')
const { confirm } = await import('@/store/confirm')

const row = (over: Partial<SessionInfo>): SessionInfo =>
  ({
    ended_at: null,
    id: 'live',
    input_tokens: 0,
    is_active: false,
    last_active: 0,
    message_count: 1,
    model: null,
    output_tokens: 0,
    preview: null,
    profile: 'default',
    source: null,
    started_at: 0,
    title: null,
    ...over
  }) as SessionInfo

function renderTile(
  requestGateway: ReturnType<typeof vi.fn>,
  options: {
    branchLoadedSession?: ReturnType<typeof vi.fn>
    runtimeIdByStoredSessionIdRef?: { current: Map<string, string> }
    sessionStateByRuntimeIdRef?: { current: Map<string, unknown> }
    updateSessionState?: ReturnType<typeof vi.fn>
  } = {}
) {
  renderHook(() =>
    useSessionTileDelegate({
      archiveSession: vi.fn(async () => undefined),
      branchLoadedSession: (options.branchLoadedSession ?? vi.fn(async () => false)) as never,
      branchStoredSession: vi.fn(async () => undefined),
      executeSlashCommand: vi.fn(async () => undefined) as never,
      removeSession: vi.fn(async () => undefined),
      requestGateway: requestGateway as never,
      runtimeIdByStoredSessionIdRef: (options.runtimeIdByStoredSessionIdRef ?? { current: new Map() }) as never,
      sessionStateByRuntimeIdRef: (options.sessionStateByRuntimeIdRef ?? { current: new Map() }) as never,
      updateSessionState: (options.updateSessionState ?? vi.fn()) as never
    })
  )
}

describe('useSessionTileDelegate resumeTile', () => {
  beforeEach(() => {
    clearSingleFlightSessionResumeState()
    setSessions([])
    vi.mocked(getLatestSessionMessages).mockClear()
  })

  afterEach(() => {
    clearSingleFlightSessionResumeState()
    setSessions([])
  })

  it('keeps a shared runtime another resume already populated when the pane read times out', async () => {
    const stored = 'shared-painted'
    const runtime = 'shared-runtime'
    setSessions([row({ id: stored, profile: 'default' })])
    const first = Promise.withResolvers<Awaited<ReturnType<typeof getLatestSessionMessages>>>()
    const late = Promise.withResolvers<Awaited<ReturnType<typeof getLatestSessionMessages>>>()
    const rpc = Promise.withResolvers<{ session_id: string }>()
    vi.mocked(getLatestSessionMessages).mockReturnValueOnce(first.promise).mockReturnValueOnce(late.promise)
    vi.mocked(requestGatewayForProfile).mockClear().mockReturnValueOnce(rpc.promise)
    const bindings = new Map<string, string>()
    const states = new Map<string, ClientSessionState>()
    const updateSessionState = vi.fn((id: string, update: (state: ClientSessionState) => ClientSessionState) => {
      const state = update(createClientSessionState())
      states.set(id, { ...state, storedSessionId: stored })
      bindings.set(stored, id)

      return state
    })
    renderTile(vi.fn(), {
      runtimeIdByStoredSessionIdRef: { current: bindings }, sessionStateByRuntimeIdRef: { current: states }, updateSessionState
    })
    const sdk = sessionTileDelegate()!.resumeTile(stored)
    const pane = sessionTileDelegate()!.resumeTile(stored, { requireTranscript: true })
    await vi.waitFor(() => expect(getLatestSessionMessages).toHaveBeenCalledTimes(2))
    rpc.resolve({ session_id: runtime })
    first.resolve({ session_id: stored, messages: [{ id: 1, role: 'user', content: 'Keep me', timestamp: 1 }] })
    expect(await sdk).toBe(runtime)
    late.reject(new Error('timeout after 30000ms'))
    await expect(pane).resolves.toBe(runtime)
    expect(requestGatewayForProfile).toHaveBeenCalledTimes(1)
    expect(updateSessionState).toHaveBeenCalledTimes(1)
    expect(states.get(runtime)?.messages).toHaveLength(1)
  })

  it('keeps a painted tile detached when timed-out history would bind an empty runtime', async () => {
    setSessions([row({ id: 'painted', profile: 'default' })])
    vi.mocked(getLatestSessionMessages).mockRejectedValueOnce(new Error('timeout after 30000ms'))
    vi.mocked(requestGatewayForProfile).mockResolvedValueOnce({ session_id: 'empty-runtime' } as never)
    const updateSessionState = vi.fn()

    renderTile(vi.fn(), { updateSessionState })
    await expect(sessionTileDelegate()!.resumeTile('painted', { requireTranscript: true })).rejects.toThrow()
    expect(updateSessionState).not.toHaveBeenCalled()
  })

  it('carries the owning profile into a cold tile resume so it cannot fork profiles', async () => {
    // A tile opens a session owned by another profile. Resuming without the
    // profile lets the gateway fall back to the launch-profile DB and clone the
    // conversation into the wrong profile (#67603). The owning profile must ride
    // both the transcript prefetch and the resume RPC.
    setSessions([row({ id: 'stored-x', profile: 'ai-engineer' })])

    const requestGateway = vi.fn(async (method: string) =>
      method === 'session.resume' ? ({ session_id: 'runtime-1' } as never) : ({} as never)
    )

    vi.mocked(requestGatewayForProfile).mockResolvedValueOnce({ session_id: 'runtime-1' } as never)

    renderTile(requestGateway)
    const runtimeId = await sessionTileDelegate()!.resumeTile('stored-x')

    expect(runtimeId).toBe('runtime-1')
    expect(getLatestSessionMessages).toHaveBeenCalledWith('stored-x', 'ai-engineer')
    expect(requestGatewayForProfile).toHaveBeenCalledWith(
      'ai-engineer',
      'session.resume',
      {
        session_id: 'stored-x',
        cols: 96,
        profile: 'ai-engineer',
        omit_messages: true
      },
      undefined,
      undefined
    )
    expect(requestGateway).not.toHaveBeenCalled()
  })

  it('carries a session row connection owner into a same-named tile resume', async () => {
    setSessions([row({ connection_id: 'source-b', id: 'stored-shared', profile: 'default' })])

    const ambientRequest = vi.fn(async () => ({}) as never)
    vi.mocked(requestGatewayForAgent).mockResolvedValueOnce({ session_id: 'runtime-shared' } as never)

    renderTile(ambientRequest)
    const runtimeId = await sessionTileDelegate()!.resumeTile('stored-shared')

    expect(runtimeId).toBe('runtime-shared')
    expect(requestGatewayForAgent).toHaveBeenCalledWith('source-b', 'default', 'session.resume', {
      session_id: 'stored-shared',
      cols: 96,
      omit_messages: true,
      profile: 'default'
    })
    expect(ambientRequest).not.toHaveBeenCalled()
  })

  it('does not paint a previous owner’s warm same-id chat into a new sidebar tile', async () => {
    const ownerRoute = { connectionId: 'second', profile: 'default' }
    const cached = {
      busy: false,
      messages: [{ id: 'private' }],
      owner: { connectionId: 'first', profile: 'default' },
      storedSessionId: 'twin'
    }
    $sessionTiles.set([{ ownerRoute, storedSessionId: 'twin' }])
    vi.mocked(requestGatewayForAgent).mockResolvedValueOnce({ session_id: 'second-runtime' } as never)
    renderTile(vi.fn(), {
      runtimeIdByStoredSessionIdRef: { current: new Map([['twin', 'first-runtime']]) },
      sessionStateByRuntimeIdRef: { current: new Map([['first-runtime', cached]]) }
    })

    try {
      expect(await sessionTileDelegate()!.resumeTile('twin')).toBe('second-runtime')
      expect(getLatestSessionMessages).toHaveBeenCalledWith('twin', ownerRoute)
    } finally {
      $sessionTiles.set([])
    }
  })

  it('routes a Bot tile prefetch and resume through its exact connection owner', async () => {
    const route = {
      connectionId: 'barry',
      mode: 'remote' as const,
      profile: 'oxcoder',
      targetProfile: 'backend-oxcoder'
    }

    setSessionOwnerHint('stored-remote', route)
    vi.mocked(requestGatewayForAgent).mockResolvedValueOnce({ session_id: 'runtime-remote' } as never)
    const ambientRequest = vi.fn(async () => ({}) as never)

    renderTile(ambientRequest)
    const runtimeId = await sessionTileDelegate()!.resumeTile('stored-remote')

    expect(runtimeId).toBe('runtime-remote')
    expect(getLatestSessionMessages).toHaveBeenCalledWith('stored-remote', {
      connectionId: 'barry',
      profile: 'backend-oxcoder'
    })
    expect(requestGatewayForAgent).toHaveBeenCalledWith('barry', 'oxcoder', 'session.resume', {
      session_id: 'stored-remote',
      cols: 96,
      omit_messages: true,
      profile: 'backend-oxcoder'
    })
    expect(ambientRequest).not.toHaveBeenCalled()
  })

  it('reuses a warm binding that still carries a transcript', async () => {
    const stateA = { busy: false, messages: [{ id: 'm1' }], storedSessionId: 'stored-a' }
    const runtimeIdByStoredSessionIdRef = { current: new Map([['stored-a', 'runtime-a']]) }
    const sessionStateByRuntimeIdRef = { current: new Map([['runtime-a', stateA]]) }
    const requestGateway = vi.fn(async () => ({}) as never)

    renderTile(requestGateway, { runtimeIdByStoredSessionIdRef, sessionStateByRuntimeIdRef })
    const runtimeId = await sessionTileDelegate()!.resumeTile('stored-a')

    expect(runtimeId).toBe('runtime-a')
    expect(requestGateway).not.toHaveBeenCalled()
    expect(getLatestSessionMessages).not.toHaveBeenCalled()
  })

  it('forces an owner-routed message snapshot into a warm tile without touching foreground state', async () => {
    const ownerRoute = { connectionId: 'remote-tile', profile: 'tile-profile', targetProfile: 'backend-tile' }

    const pending = {
      id: 'user-pending',
      parts: [{ type: 'text', text: 'local pending prompt' }],
      pending: true,
      role: 'user'
    }

    const warm = { busy: false, messages: [pending], storedSessionId: 'stored-tile' }
    const runtimeIdByStoredSessionIdRef = { current: new Map([['stored-tile', 'runtime-tile']]) }
    const states = { current: new Map([['runtime-tile', warm]]) }

    const update = vi.fn((id, updater) => {
      const next = updater(states.current.get(id))
      states.current.set(id, next)

      return next
    })

    $activeSessionId.set('runtime-foreground')
    $sessionTiles.set([{ ownerRoute, runtimeId: 'runtime-tile', storedSessionId: 'stored-tile' }] as never)
    stashSessionDraft('stored-tile', 'unsent tile draft', [])
    vi.mocked(requestGatewayForAgent).mockResolvedValueOnce({
      info: { model: 'snapshot-model' },
      message_count: 2,
      messages: [
        { content: 'new prompt', role: 'user', timestamp: 1 },
        { content: 'new answer', role: 'assistant', timestamp: 2 }
      ],
      resumed: 'stored-tile',
      running: true,
      session_id: 'runtime-tile'
    } as never)

    renderTile(vi.fn(), {
      runtimeIdByStoredSessionIdRef,
      sessionStateByRuntimeIdRef: states,
      updateSessionState: update
    })

    await sessionTileDelegate()!.resumeTile('stored-tile', { authoritativeSnapshot: true })

    expect(requestGatewayForAgent).toHaveBeenCalledWith('remote-tile', 'tile-profile', 'session.resume', {
      cols: 96,
      omit_messages: false,
      profile: 'backend-tile',
      session_id: 'stored-tile'
    })
    expect(getLatestSessionMessages).not.toHaveBeenCalled()
    expect(states.current.get('runtime-tile')).toMatchObject({ busy: true, model: 'snapshot-model' })
    expect(JSON.stringify(states.current.get('runtime-tile')?.messages)).toContain('new answer')
    expect(states.current.get('runtime-tile')?.messages).toContainEqual(pending)
    expect($activeSessionId.get()).toBe('runtime-foreground')
    expect(takeSessionDraft('stored-tile').text).toBe('unsent tile draft')

    clearSessionDraft('stored-tile')
    $activeSessionId.set(null)
    $sessionTiles.set([])
  })

  it('preserves a newer completed tile turn when an older authoritative snapshot arrives late', async () => {
    const ownerRoute = { connectionId: 'remote-tile', profile: 'tile-profile', targetProfile: 'backend-tile' }

    const baseline = {
      busy: false,
      messages: [
        { id: 'old-user', parts: [{ type: 'text', text: 'old prompt' }], role: 'user' },
        { id: 'old-answer', parts: [{ type: 'text', text: 'old answer' }], role: 'assistant' }
      ],
      storedSessionId: 'stored-tile'
    }

    const runtimeIdByStoredSessionIdRef = { current: new Map([['stored-tile', 'runtime-tile']]) }
    const states = { current: new Map([['runtime-tile', baseline]]) }

    const update = vi.fn((id, updater) => {
      const next = updater(states.current.get(id))
      states.current.set(id, next)

      return next
    })

    let resolveSnapshot!: (value: unknown) => void
    const snapshot = new Promise(resolve => (resolveSnapshot = resolve))

    vi.mocked(requestGatewayForAgent).mockReset()
    vi.mocked(requestGatewayForAgent).mockReturnValueOnce(snapshot as never)
    $sessionTiles.set([{ ownerRoute, runtimeId: 'runtime-tile', storedSessionId: 'stored-tile' }] as never)
    renderTile(vi.fn(), {
      runtimeIdByStoredSessionIdRef,
      sessionStateByRuntimeIdRef: states,
      updateSessionState: update
    })

    const refreshing = sessionTileDelegate()!.resumeTile('stored-tile', { authoritativeSnapshot: true })
    await vi.waitFor(() => expect(requestGatewayForAgent).toHaveBeenCalledTimes(1))

    const completed = {
      ...baseline,
      messages: [
        ...baseline.messages,
        { id: 'new-user', parts: [{ type: 'text', text: 'new prompt' }], role: 'user' },
        { id: 'new-answer', parts: [{ type: 'text', text: 'new completed answer' }], role: 'assistant' }
      ]
    }

    states.current.set('runtime-tile', completed as never)
    resolveSnapshot({
      messages: [
        { content: 'old prompt', role: 'user', timestamp: 1 },
        { content: 'old answer', role: 'assistant', timestamp: 2 }
      ],
      resumed: 'stored-tile',
      running: false,
      session_id: 'runtime-tile'
    })
    await refreshing

    const merged = states.current.get('runtime-tile')?.messages

    // Each turn once, in order: the snapshot's rows, then the newer turn as the tile had it.
    expect(merged?.map(message => message.parts[0]?.text)).toEqual([
      'old prompt',
      'old answer',
      'new prompt',
      'new completed answer'
    ])
    expect(merged?.slice(2)).toEqual(completed.messages.slice(2))
    $sessionTiles.set([])
  })

  it('serializes an authoritative gap snapshot after an omitted-message resume already in flight', async () => {
    const ownerRoute = { connectionId: 'remote-tile', profile: 'tile-profile', targetProfile: 'backend-tile' }
    const oldMessage = { id: 'old-user', parts: [{ type: 'text', text: 'old prompt' }], role: 'user' }

    const pending = {
      id: 'user-pending',
      parts: [{ type: 'text', text: 'local pending prompt' }],
      pending: true,
      role: 'user'
    }

    const warm = { busy: false, messages: [oldMessage, pending], storedSessionId: 'stored-tile' }
    const runtimeIdByStoredSessionIdRef = { current: new Map([['stored-tile', 'runtime-tile']]) }
    const states = { current: new Map([['runtime-tile', warm]]) }

    const update = vi.fn((id, updater) => {
      const next = updater(states.current.get(id))
      states.current.set(id, next)

      return next
    })

    let resolveNormal!: (value: unknown) => void
    let resolveAuthoritative!: (value: unknown) => void
    const normalResponse = new Promise(resolve => (resolveNormal = resolve))
    const authoritativeResponse = new Promise(resolve => (resolveAuthoritative = resolve))

    vi.mocked(requestGatewayForAgent).mockReset()
    vi.mocked(requestGatewayForAgent).mockImplementation(
      async (_connectionId, _profile, _method, params) =>
        (params?.omit_messages ? normalResponse : authoritativeResponse) as never
    )

    $activeSessionId.set('runtime-foreground')
    $sessionTiles.set([{ ownerRoute, runtimeId: 'runtime-tile', storedSessionId: 'stored-tile' }] as never)
    stashSessionDraft('stored-tile', 'unsent tile draft', [])
    renderTile(vi.fn(), {
      runtimeIdByStoredSessionIdRef,
      sessionStateByRuntimeIdRef: states,
      updateSessionState: update
    })

    const normal = singleFlightSessionResume(
      'stored-tile',
      () =>
        requestGatewayForAgent('remote-tile', 'tile-profile', 'session.resume', {
          omit_messages: true,
          profile: 'backend-tile',
          session_id: 'stored-tile'
        }),
      { scope: ownerRoute }
    )

    await vi.waitFor(() => expect(requestGatewayForAgent).toHaveBeenCalledTimes(1))

    let authoritativeSettled = false

    const authoritative = sessionTileDelegate()!
      .resumeTile('stored-tile', { authoritativeSnapshot: true })
      .finally(() => (authoritativeSettled = true))

    await new Promise(resolve => setTimeout(resolve, 0))
    expect(requestGatewayForAgent).toHaveBeenCalledTimes(1)

    resolveNormal({ messages: [], resumed: 'stored-tile', session_id: 'runtime-tile' })
    await normal
    await Promise.resolve()
    expect(authoritativeSettled).toBe(false)
    expect(states.current.get('runtime-tile')?.messages).toEqual([oldMessage, pending])

    await vi.waitFor(() => expect(requestGatewayForAgent).toHaveBeenCalledTimes(2))
    expect(requestGatewayForAgent).toHaveBeenLastCalledWith('remote-tile', 'tile-profile', 'session.resume', {
      cols: 96,
      omit_messages: false,
      profile: 'backend-tile',
      session_id: 'stored-tile'
    })

    resolveAuthoritative({
      info: { model: 'snapshot-model' },
      messages: [
        { content: 'new prompt', role: 'user', timestamp: 1 },
        { content: 'new answer', role: 'assistant', timestamp: 2 }
      ],
      resumed: 'stored-tile',
      session_id: 'runtime-tile'
    })
    await authoritative

    expect(JSON.stringify(states.current.get('runtime-tile')?.messages)).toContain('new answer')
    expect(states.current.get('runtime-tile')?.messages).toContainEqual(pending)
    expect($activeSessionId.get()).toBe('runtime-foreground')
    expect(takeSessionDraft('stored-tile').text).toBe('unsent tile draft')

    clearSessionDraft('stored-tile')
    $activeSessionId.set(null)
    $sessionTiles.set([])
  })

  it('fails the reopen of a dropped chat whose history cannot be read, so the tab offers Retry', async () => {
    // Only a turn that ran after the memory cap dropped the history is cached.
    const partial = { busy: false, messages: [{ id: 'late', role: 'user' }], storedSessionId: 'stored-dropped' }
    const updateSessionState = vi.fn()
    $sessionTiles.set([{ runtimeId: 'runtime-dropped', storedSessionId: 'stored-dropped' }])
    markTranscriptReleased('runtime-dropped')
    vi.mocked(getLatestSessionMessages).mockRejectedValueOnce(new Error('timeout after 30000ms'))

    renderTile(vi.fn(), {
      runtimeIdByStoredSessionIdRef: { current: new Map([['stored-dropped', 'runtime-dropped']]) },
      sessionStateByRuntimeIdRef: { current: new Map([['runtime-dropped', partial]]) },
      updateSessionState
    })

    await expect(
      sessionTileDelegate()!.resumeTile('stored-dropped', { refreshTranscript: true, requireTranscript: true })
    ).rejects.toThrow('timeout after 30000ms')
    expect(updateSessionState).not.toHaveBeenCalled()
    expect($releasedTranscripts.get().has('runtime-dropped')).toBe(true)

    // A later successful refresh, from any caller, restores the history and clears the mark.
    vi.mocked(getLatestSessionMessages).mockResolvedValueOnce({
      messages: [{ id: 'early', content: 'early', role: 'user' }],
      session_id: 'stored-dropped'
    } as never)
    await sessionTileDelegate()!.resumeTile('stored-dropped', { refreshTranscript: true })
    expect($releasedTranscripts.get().has('runtime-dropped')).toBe(false)
    clearTranscriptReleased('runtime-dropped')
    $sessionTiles.set([])
  })

  it('keeps a mark set by an eviction that the refreshed publish triggers', async () => {
    const partial = { busy: false, messages: [{ id: 'late', role: 'user' }], storedSessionId: 'stored-big' }
    $sessionTiles.set([{ runtimeId: 'runtime-big', storedSessionId: 'stored-big' }])
    markTranscriptReleased('runtime-big')
    vi.mocked(getLatestSessionMessages).mockResolvedValueOnce({
      messages: [{ id: 'early', content: 'early', role: 'user' }],
      session_id: 'stored-big'
    } as never)

    // The merged transcript is over budget: publishing it evicts the chat again.
    renderTile(vi.fn(), {
      runtimeIdByStoredSessionIdRef: { current: new Map([['stored-big', 'runtime-big']]) },
      sessionStateByRuntimeIdRef: { current: new Map([['runtime-big', partial]]) },
      updateSessionState: vi.fn(() => markTranscriptReleased('runtime-big'))
    })

    await sessionTileDelegate()!.resumeTile('stored-big', { refreshTranscript: true })
    expect($releasedTranscripts.get().has('runtime-big')).toBe(true)
    clearTranscriptReleased('runtime-big')
    $sessionTiles.set([])
  })

  it('merges persisted messages into a warm tile on explicit reopen (#96183)', async () => {
    const stateA = {
      busy: false,
      messages: [{ id: 'm1', parts: [{ type: 'text', text: 'old' }], role: 'user' }],
      storedSessionId: 'stored-a'
    }

    const runtimeIdByStoredSessionIdRef = { current: new Map([['stored-a', 'runtime-a']]) }
    const sessionStateByRuntimeIdRef = { current: new Map([['runtime-a', stateA]]) }
    const updateSessionState = vi.fn((_id, updater) => updater(stateA))
    const requestGateway = vi.fn(async () => ({}) as never)

    vi.mocked(getLatestSessionMessages).mockResolvedValueOnce({
      messages: [
        { id: 'm1', content: 'old', role: 'user' },
        { id: 'm2', content: 'cron delivery', role: 'user' }
      ],
      session_id: 'stored-a'
    } as never)

    renderTile(requestGateway, { runtimeIdByStoredSessionIdRef, sessionStateByRuntimeIdRef, updateSessionState })
    const runtimeId = await sessionTileDelegate()!.resumeTile('stored-a', { refreshTranscript: true })

    expect(runtimeId).toBe('runtime-a')
    expect(requestGateway).not.toHaveBeenCalled()
    expect(getLatestSessionMessages).toHaveBeenCalled()
    expect(updateSessionState).toHaveBeenCalled()

    const updater = updateSessionState.mock.calls[0][1] as (state: typeof stateA) => {
      messages: Array<{ parts?: Array<{ text?: string }> }>
    }

    const next = updater(stateA)
    const texts = next.messages.flatMap(message => (message.parts ?? []).map(part => part.text ?? ''))

    expect(texts.some(text => text.includes('cron delivery'))).toBe(true)
  })

  it('keeps a completed tool card when a Bot Chat tile refreshes its final reply', async () => {
    const state = {
      busy: false,
      storedSessionId: 'stored-bot',
      streamId: null,
      messages: [
        { id: 'prompt', rowId: 10, role: 'user', parts: [{ type: 'text', text: 'Find the answer' }] },
        {
          id: 'tool-stream',
          role: 'assistant',
          interim: true,
          pending: false,
          parts: [
            {
              type: 'tool-call',
              toolCallId: 'search-1',
              toolName: 'web_search',
              args: { query: 'answer' },
              result: 'Found it',
              completedAt: 2
            }
          ]
        },
        {
          id: 'reply',
          rowId: 13,
          role: 'assistant',
          pending: false,
          parts: [{ type: 'text', text: 'The answer is here.' }]
        }
      ]
    } as ClientSessionState

    const states = { current: new Map([['runtime-bot', state]]) }

    const update = vi.fn((_id, updater) => {
      const next = updater(states.current.get(_id))
      states.current.set(_id, next)

      return next
    })

    setSessions([row({ id: 'stored-bot', profile: 'bot', title: 'Bot Chat' })])
    vi.mocked(getLatestSessionMessages).mockResolvedValueOnce({
      session_id: 'stored-bot',
      messages: [
        { role: 'user', row_id: 10, content: 'Find the answer', timestamp: 1 },
        { role: 'assistant', row_id: 13, content: 'The answer is here.', timestamp: 3 }
      ]
    } as never)
    renderTile(vi.fn(), {
      runtimeIdByStoredSessionIdRef: { current: new Map([['stored-bot', 'runtime-bot']]) },
      sessionStateByRuntimeIdRef: states,
      updateSessionState: update
    })

    await sessionTileDelegate()!.resumeTile('stored-bot', { refreshTranscript: true })

    expect(
      states.current
        .get('runtime-bot')!
        .messages.flatMap(message => message.parts)
        .filter(part => part.type === 'tool-call')
    ).toMatchObject([{ toolCallId: 'search-1', result: 'Found it' }])

    // The same reply text on another durable row must not inherit this tool.
    states.current.set('runtime-bot', state)
    vi.mocked(getLatestSessionMessages).mockResolvedValueOnce({
      session_id: 'stored-bot',
      messages: [
        { role: 'user', row_id: 10, content: 'Find the answer', timestamp: 1 },
        { role: 'assistant', row_id: 14, content: 'The answer is here.', timestamp: 4 }
      ]
    } as never)

    await sessionTileDelegate()!.resumeTile('stored-bot', { refreshTranscript: true })

    expect(
      states.current
        .get('runtime-bot')!
        .messages.flatMap(message => message.parts)
        .filter(part => part.type === 'tool-call')
    ).toEqual([])
  })

  it('refreshes a retained live tile even when the reverse lookup is absent', async () => {
    const state = {
      busy: true,
      streamId: 'assistant-stream-live',
      storedSessionId: 'stored-retained',
      messages: [
        { id: 'old-user', role: 'user', parts: [{ type: 'text', text: 'earlier prompt' }] },
        { id: 'old-assistant', role: 'assistant', parts: [{ type: 'text', text: 'Hello earlier answer' }] },
        { id: 'user-live', role: 'user', parts: [{ type: 'text', text: 'prompt' }] },
        { id: 'assistant-stream-live', role: 'assistant', pending: true, parts: [{ type: 'text', text: 'Hello' }] }
      ]
    }

    const states = { current: new Map([['runtime-retained', state]]) }

    const update = vi.fn((_id, updater) => {
      const next = updater(states.current.get(_id))
      states.current.set(_id, next)

      return next
    })

    setSessions([row({ id: 'stored-retained', profile: 'default' })])
    $sessionTiles.set([{ storedSessionId: 'stored-retained', runtimeId: 'runtime-retained' }] as never)
    vi.mocked(getLatestSessionMessages).mockResolvedValueOnce({
      session_id: 'stored-retained',
      messages: [
        { role: 'user', content: 'earlier prompt', timestamp: 0.5 },
        { role: 'assistant', content: 'Hello earlier answer', timestamp: 0.6 },
        { role: 'user', content: 'prompt', timestamp: 1 },
        { role: 'system', content: 'external notice', timestamp: 2 }
      ]
    } as never)
    vi.mocked(requestGatewayForProfile).mockResolvedValueOnce({
      session_id: 'runtime-retained',
      info: { running: true }
    } as never)
    const request = vi.fn()
    renderTile(request, { sessionStateByRuntimeIdRef: states, updateSessionState: update })

    try {
      expect(await sessionTileDelegate()!.resumeTile('stored-retained', { refreshTranscript: true })).toBe(
        'runtime-retained'
      )
      const refreshed = states.current.get('runtime-retained')!
      expect(JSON.stringify(refreshed.messages)).toContain('external notice')
      expect(refreshed.messages.find(message => message.id === state.streamId)).toEqual(state.messages[3])
      expect(refreshed.busy).toBe(true)

      // REST may finish before the next WS delta; keep one, fuller answer.
      states.current.set('runtime-retained', state)
      vi.mocked(getLatestSessionMessages).mockResolvedValueOnce({
        session_id: 'stored-retained',
        messages: [
          { role: 'user', content: 'earlier prompt', timestamp: 0.5 },
          { role: 'assistant', content: 'Hello earlier answer', timestamp: 0.6 },
          { role: 'user', content: 'prompt', timestamp: 1 },
          { role: 'assistant', content: 'Hello world', timestamp: 2 }
        ]
      } as never)
      await sessionTileDelegate()!.resumeTile('stored-retained', { refreshTranscript: true })
      const answers = states.current.get('runtime-retained')!.messages.filter(message => message.role === 'assistant')
      expect(answers.map(message => message.parts.map(part => part.text).join(''))).toEqual([
        'Hello earlier answer',
        'Hello world'
      ])
    } finally {
      vi.mocked(requestGatewayForProfile).mockReset()
      $sessionTiles.set([])
    }
  })

  it('merges delayed refreshes against the latest streaming and completed state', async () => {
    const initial = {
      busy: true,
      streamId: 'assistant-stream-live',
      storedSessionId: 'stored-delay',
      messages: [
        { id: 'user-live', role: 'user', parts: [{ type: 'text', text: 'prompt' }] },
        { id: 'assistant-stream-live', role: 'assistant', pending: true, parts: [{ type: 'text', text: 'Hello' }] }
      ]
    }

    const states = { current: new Map([['runtime-delay', initial]]) }

    const update = vi.fn((_id, updater) => {
      const next = updater(states.current.get(_id))
      states.current.set(_id, next)

      return next
    })

    renderTile(vi.fn(), {
      runtimeIdByStoredSessionIdRef: { current: new Map([['stored-delay', 'runtime-delay']]) },
      sessionStateByRuntimeIdRef: states,
      updateSessionState: update
    })

    for (const scenario of ['streaming', 'completed', 'compacted']) {
      const pending = scenario === 'streaming'
      states.current.set('runtime-delay', initial)
      let release!: (value: never) => void
      let started!: () => void

      const fetching = new Promise<void>(resolve => {
        started = resolve
      })

      vi.mocked(getLatestSessionMessages).mockImplementationOnce(() => {
        started()

        return new Promise(resolve => {
          release = resolve
        })
      })
      const refreshing = sessionTileDelegate()!.resumeTile('stored-delay', { refreshTranscript: true })
      await fetching

      const current = {
        ...initial,
        busy: pending,
        streamId: pending ? initial.streamId : null,
        messages: [
          ...(scenario === 'compacted'
            ? [{ id: 'old-answer', role: 'assistant', parts: [{ type: 'text', text: 'Hello earlier answer' }] }]
            : []),
          initial.messages[0],
          {
            ...initial.messages[1],
            pending,
            parts: [{ type: 'text', text: pending ? 'Hello newer delta' : 'Hello completed' }]
          }
        ]
      }

      states.current.set('runtime-delay', current as never)
      release({
        session_id: 'stored-delay',
        messages: [
          { role: 'user', content: 'prompt', timestamp: 1 },
          { role: 'system', content: 'external notice', timestamp: 2 },
          ...(scenario === 'compacted' ? [{ role: 'assistant', content: 'Hello completed', timestamp: 3 }] : [])
        ]
      } as never)
      await refreshing
      const refreshed = states.current.get('runtime-delay')!
      expect(refreshed.busy).toBe(pending)
      expect(refreshed.streamId).toBe(current.streamId)
      expect(refreshed.messages.filter(message => message.role === 'assistant')).toEqual([
        current.messages[current.messages.length - 1]
      ])
      expect(JSON.stringify(refreshed.messages)).toContain('external notice')
    }
  })

  it('falls through to a real resume when the warm binding has no transcript (post-wake empty tile)', async () => {
    // Sleep/wake regression: a released/stale cached state (messages: []) must
    // NOT satisfy the warm path — reusing it re-bound the tile to a dead
    // runtime id and painted the pane permanently empty.
    setSessions([row({ id: 'stored-b', profile: 'default' })])

    const staleState = { busy: false, messages: [], storedSessionId: 'stored-b' }
    const runtimeIdByStoredSessionIdRef = { current: new Map([['stored-b', 'runtime-dead']]) }
    const sessionStateByRuntimeIdRef = { current: new Map([['runtime-dead', staleState]]) }

    const requestGateway = vi.fn(async () => ({}) as never)

    vi.mocked(requestGatewayForProfile).mockResolvedValueOnce({ session_id: 'runtime-fresh' } as never)

    renderTile(requestGateway, { runtimeIdByStoredSessionIdRef, sessionStateByRuntimeIdRef })
    const runtimeId = await sessionTileDelegate()!.resumeTile('stored-b')

    expect(runtimeId).toBe('runtime-fresh')
    expect(requestGatewayForProfile).toHaveBeenCalledWith(
      'default',
      'session.resume',
      {
        session_id: 'stored-b',
        cols: 96,
        profile: 'default',
        omit_messages: true
      },
      undefined,
      undefined
    )
  })

  it('clears a dropped chat\'s mark before the cold reload publishes, so an eviction it triggers re-marks it', async () => {
    setSessions([row({ id: 'stored-cold', profile: 'default' })])
    $sessionTiles.set([{ runtimeId: 'runtime-cold', storedSessionId: 'stored-cold' }])
    markTranscriptReleased('runtime-cold')
    vi.mocked(requestGatewayForProfile).mockResolvedValueOnce({
      messages: [{ id: 'early', content: 'early', role: 'user' }],
      session_id: 'runtime-cold'
    } as never)
    let markedAtPublish: boolean | undefined

    renderTile(vi.fn(), {
      updateSessionState: vi.fn(() => {
        markedAtPublish ??= $releasedTranscripts.get().has('runtime-cold')
      })
    })

    await sessionTileDelegate()!.resumeTile('stored-cold')
    expect(markedAtPublish).toBe(false)

    // A resume that recovers no history (REST timed out, messages omitted) keeps the mark.
    markTranscriptReleased('runtime-cold')
    vi.mocked(getLatestSessionMessages).mockRejectedValueOnce(new Error('timeout after 30000ms'))
    vi.mocked(requestGatewayForProfile).mockResolvedValueOnce({ session_id: 'runtime-cold' } as never)
    await sessionTileDelegate()!.resumeTile('stored-cold')
    expect($releasedTranscripts.get().has('runtime-cold')).toBe(true)
    clearTranscriptReleased('runtime-cold')
    $sessionTiles.set([])
  })

  it('hydrates the tile model and provider from resume info', async () => {
    setSessions([row({ id: 'stored-model', profile: 'default' })])

    const updateSessionState = vi.fn()

    vi.mocked(requestGatewayForProfile).mockResolvedValueOnce({
      info: { fast: true, model: 'gpt-5', provider: 'openai', reasoning_effort: 'high', running: false },
      session_id: 'runtime-model'
    } as never)

    renderTile(vi.fn(), { updateSessionState })
    const runtimeId = await sessionTileDelegate()!.resumeTile('stored-model')

    expect(runtimeId).toBe('runtime-model')
    expect(updateSessionState).toHaveBeenCalled()

    const updater = updateSessionState.mock.calls[0][1] as (state: { messages: unknown[] }) => Record<string, unknown>
    const next = updater({ messages: [] })

    expect(next.model).toBe('gpt-5')
    expect(next.provider).toBe('openai')
    expect(next.reasoningEffort).toBe('high')
    expect(next.reasoningEffortPending).toBe(false)
    expect(next.fast).toBe(true)
  })

  it("keeps the tile's effort pending when the deferred-build resume has not reported it (#79807)", async () => {
    setSessions([row({ id: 'stored-lazy', profile: 'default' })])

    const updateSessionState = vi.fn()

    vi.mocked(requestGatewayForProfile).mockResolvedValueOnce({
      info: { lazy: true, model: 'gpt-5', running: false },
      session_id: 'runtime-lazy'
    } as never)

    renderTile(vi.fn(), { updateSessionState })
    await sessionTileDelegate()!.resumeTile('stored-lazy')

    const updater = updateSessionState.mock.calls[0][1] as (state: ClientSessionState) => ClientSessionState
    const next = updater(createClientSessionState('stored-lazy'))

    expect(reasoningEffortPending(next)).toBe(true)
  })

  it('invalidateRuntimeBindings clears the stored→runtime map so tiles re-resume after reconnect', async () => {
    setSessions([row({ id: 'stored-c', profile: 'default' })])

    const liveState = { busy: false, messages: [{ id: 'm1' }], storedSessionId: 'stored-c' }

    const runtimeIdByStoredSessionIdRef = {
      current: new Map([
        ['stored-c', 'runtime-dead'],
        // A canonical binding: the runtime id IS the durable id, which no backend can re-mint.
        ['local-open', 'local-open']
      ])
    }

    const sessionStateByRuntimeIdRef = { current: new Map([['runtime-dead', liveState]]) }

    const requestGateway = vi.fn(async () => ({}) as never)

    vi.mocked(requestGatewayForProfile).mockResolvedValueOnce({ session_id: 'runtime-fresh' } as never)

    renderTile(requestGateway, { runtimeIdByStoredSessionIdRef, sessionStateByRuntimeIdRef })

    // Gateway reconnect (what resetTileRuntimeBindings calls on wake):
    sessionTileDelegate()!.invalidateRuntimeBindings!()
    expect([...runtimeIdByStoredSessionIdRef.current]).toEqual([['local-open', 'local-open']])

    // The next resume goes cold instead of reusing the dead binding.
    const runtimeId = await sessionTileDelegate()!.resumeTile('stored-c')
    expect(runtimeId).toBe('runtime-fresh')
  })

  // #159809: mid-turn WS drop (code 1005) while a tile is mounted; the turn
  // finishes server-side while detached, leaving the session parked under the
  // SAME runtime id. On reconnect the tile re-resumes and must clear stale
  // running/timer state AND merge the completed turn's final answer from REST.
  it('merges completed reply and clears stale running state when a mounted tile re-resumes the same parked runtime (#159809)', async () => {
    setSessions([row({ id: 'stored-159809', profile: 'default' })])

    const staleBusyState = {
      ...createClientSessionState('stored-159809', [
        { id: 'u1', role: 'user' as const, parts: [{ type: 'text' as const, text: 'Run long task' }] },
        {
          id: 'assistant-stream-rt-parked',
          pending: true,
          role: 'assistant' as const,
          parts: [{ type: 'text' as const, text: 'Working...' }]
        }
      ]),
      awaitingResponse: true,
      busy: true,
      streamId: 'assistant-stream-rt-parked',
      turnLive: true,
      turnStartedAt: 10_000
    }

    const runtimeIdByStoredSessionIdRef = { current: new Map<string, string>() }
    const sessionStateByRuntimeIdRef = { current: new Map<string, ClientSessionState>([['rt-parked', staleBusyState]]) }
    let latestState: ClientSessionState = staleBusyState

    const updateSessionState = vi.fn((runtimeId: string, updater: (state: ClientSessionState) => ClientSessionState) => {
      latestState = updater(sessionStateByRuntimeIdRef.current.get(runtimeId) ?? createClientSessionState('stored-159809'))
      sessionStateByRuntimeIdRef.current.set(runtimeId, latestState)

      return latestState
    })

    vi.mocked(getLatestSessionMessages).mockResolvedValueOnce({
      messages: [
        { id: 1, role: 'user', content: 'Run long task', timestamp: 10 },
        { id: 2, role: 'assistant', content: 'Final completed answer', timestamp: 20 }
      ],
      session_id: 'stored-159809'
    } as never)

    vi.mocked(requestGatewayForProfile).mockResolvedValueOnce({
      info: { running: false },
      messages: [],
      messages_omitted: true,
      resumed: 'stored-159809',
      running: false,
      session_id: 'rt-parked',
      session_key: 'stored-159809'
    } as never)

    renderTile(vi.fn(async () => ({}) as never), {
      runtimeIdByStoredSessionIdRef,
      sessionStateByRuntimeIdRef,
      updateSessionState
    })

    const runtimeId = await sessionTileDelegate()!.resumeTile('stored-159809')

    expect(runtimeId).toBe('rt-parked')
    expect(latestState.busy).toBe(false)
    expect(latestState.awaitingResponse).toBe(false)
    expect(latestState.turnLive).toBe(false)
    expect(latestState.turnStartedAt).toBeNull()
    expect(latestState.messages.map(m => m.parts.map(p => ('text' in p ? p.text : '')).join(''))).toEqual([
      'Run long task',
      'Final completed answer'
    ])
  })

  // A turn that commits between the cold REST read and the idle `session.resume`
  // leaves that early page without the reply; the idle resume is the barrier, so
  // a merged tail that is still the local stream row must be read again.
  it('re-reads the page after an idle resume when the reply committed after the early REST read', async () => {
    setSessions([row({ id: 'stored-barrier', profile: 'default' })])

    const userRow = { id: 1, role: 'user' as const, content: 'Run long task', timestamp: 10 }

    const staleBusyState = {
      ...createClientSessionState('stored-barrier', [
        ...toChatMessages([userRow]),
        {
          id: 'assistant-stream-barrier',
          pending: true,
          role: 'assistant' as const,
          parts: [{ type: 'text' as const, text: 'Working...' }]
        }
      ]),
      awaitingResponse: true,
      busy: true,
      streamId: 'assistant-stream-barrier',
      turnLive: true,
      turnStartedAt: 10_000
    }

    const sessionStateByRuntimeIdRef = { current: new Map<string, ClientSessionState>([['rt-barrier', staleBusyState]]) }
    let latestState: ClientSessionState = staleBusyState

    const updateSessionState = vi.fn((runtimeId: string, updater: (state: ClientSessionState) => ClientSessionState) => {
      latestState = updater(sessionStateByRuntimeIdRef.current.get(runtimeId) ?? createClientSessionState('stored-barrier'))
      sessionStateByRuntimeIdRef.current.set(runtimeId, latestState)

      return latestState
    })

    // Early read: the turn has not committed yet.
    vi.mocked(getLatestSessionMessages).mockResolvedValueOnce({
      messages: [userRow],
      session_id: 'stored-barrier'
    } as never)
    // After the idle resume answers, the reply is durable.
    vi.mocked(getLatestSessionMessages).mockResolvedValueOnce({
      messages: [userRow, { id: 2, role: 'assistant', content: 'Final completed answer', timestamp: 20 }],
      session_id: 'stored-barrier'
    } as never)

    vi.mocked(requestGatewayForProfile).mockResolvedValueOnce({
      info: { running: false },
      messages: [],
      messages_omitted: true,
      resumed: 'stored-barrier',
      running: false,
      session_id: 'rt-barrier',
      session_key: 'stored-barrier'
    } as never)

    renderTile(vi.fn(async () => ({}) as never), {
      runtimeIdByStoredSessionIdRef: { current: new Map<string, string>() },
      sessionStateByRuntimeIdRef,
      updateSessionState
    })

    expect(await sessionTileDelegate()!.resumeTile('stored-barrier')).toBe('rt-barrier')
    expect(latestState.messages.map(m => m.parts.map(p => ('text' in p ? p.text : '')).join(''))).toEqual([
      'Run long task',
      'Final completed answer'
    ])
    expect(latestState.busy).toBe(false)
    expect(latestState.streamId).toBeNull()
    expect(getLatestSessionMessages).toHaveBeenCalledTimes(2)
  })

  // A long disconnected turn can push every loaded row off the newest
  // 120-row page; the cold tile resume must page back to an overlapping row
  // instead of replacing the loaded history with that page.
  it('keeps earlier loaded tile history when a disconnected turn pushes it off the newest page', async () => {
    setSessions([row({ id: 'stored-long', profile: 'default' })])

    const stored = (id: number) => ({
      id,
      role: (id % 2 ? 'user' : 'assistant') as 'assistant' | 'user',
      content: `row ${id}`,
      timestamp: 1_000 + id
    })

    const range = (from: number, to: number) => Array.from({ length: to - from + 1 }, (_, i) => from + i)
    const backend = range(1, 320)
    const LIMIT = 120

    const latestPage = (offset: number) => {
      const end = Math.max(0, backend.length - offset)
      const messages = backend.slice(Math.max(0, end - LIMIT), end).map(stored)

      return {
        messages,
        pagination: { limit: LIMIT, offset, order: 'latest' as const, returned: messages.length },
        session_id: 'stored-long'
      }
    }

    const loaded = toChatMessages(range(1, 4).map(stored))
    const idleState = createClientSessionState('stored-long', loaded)

    const sessionStateByRuntimeIdRef = { current: new Map<string, ClientSessionState>([['rt-long', idleState]]) }
    let latestState: ClientSessionState = idleState

    const updateSessionState = vi.fn((runtimeId: string, updater: (state: ClientSessionState) => ClientSessionState) => {
      latestState = updater(sessionStateByRuntimeIdRef.current.get(runtimeId) ?? createClientSessionState('stored-long'))
      sessionStateByRuntimeIdRef.current.set(runtimeId, latestState)

      return latestState
    })

    vi.mocked(getLatestSessionMessages).mockResolvedValueOnce(latestPage(0) as never)
    vi.mocked(getOlderSessionMessages).mockImplementation(async (_id, _scope, offset) => latestPage(offset ?? 0) as never)

    vi.mocked(requestGatewayForProfile).mockResolvedValueOnce({
      info: { running: false },
      messages: [],
      messages_omitted: true,
      resumed: 'stored-long',
      running: false,
      session_id: 'rt-long',
      session_key: 'stored-long'
    } as never)

    renderTile(vi.fn(async () => ({}) as never), {
      runtimeIdByStoredSessionIdRef: { current: new Map<string, string>() },
      sessionStateByRuntimeIdRef,
      updateSessionState
    })

    expect(await sessionTileDelegate()!.resumeTile('stored-long')).toBe('rt-long')
    expect(latestState.messages.map(message => message.rowId)).toEqual(range(1, 320))

    vi.mocked(getOlderSessionMessages).mockReset()
  })

  it.each([true, false])('keeps one stream on a truncated tile refresh (prior reply: %s)', async prior => {
    const sub = '11111111-2222-4333-8444-555555555555'
    const stream = {
      id: 'assistant-stream-trunc',
      role: 'assistant' as const,
      pending: true,
      parts: [
        { type: 'tool-call' as const, toolCallId: 'c1', toolName: 'terminal', args: {}, argsText: '{}', result: 'ok' },
        { type: 'tool-call' as const, toolCallId: 'c2', toolName: 'terminal', args: {}, argsText: '{}', result: 'ok' }
      ]
    }
    const initial = {
      ...createClientSessionState('stored-trunc', [
        ...(prior ? [{ id: 'r-10', role: 'assistant' as const, rowId: 10, parts: [textPart('prev')] }] : []),
        { id: `user-${sub}`, role: 'user', parts: [textPart('run the release checks')] },
        stream
      ]),
      busy: true,
      streamId: stream.id
    }
    const states = { current: new Map<string, ClientSessionState>([['rt-trunc', initial]]) }
    const update = vi.fn((_id: string, updater: (state: ClientSessionState) => ClientSessionState) => {
      const next = updater(states.current.get(_id)!)
      states.current.set(_id, next)

      return next
    })

    // Tail page contains only the later tool call c2; the older user row fell off
    // and paging back returns empty (simulating the overlap cap / transient miss).
    vi.mocked(getLatestSessionMessages).mockResolvedValueOnce({
      session_id: 'stored-trunc',
      messages: [
        {
          id: 200,
          role: 'assistant',
          content: '',
          timestamp: 200,
          tool_calls: [{ id: 'c2', type: 'function', function: { name: 'terminal', arguments: '{}' } }]
        },
        { id: 201, role: 'tool', content: 'ok', tool_call_id: 'c2', tool_name: 'terminal', timestamp: 201 }
      ],
      pagination: { limit: 120, offset: 0, order: 'latest', returned: 2, has_more: false }
    } as never)
    vi.mocked(getOlderSessionMessages).mockResolvedValue({ session_id: 'stored-trunc', messages: [] } as never)

    renderTile(vi.fn(), {
      runtimeIdByStoredSessionIdRef: { current: new Map([['stored-trunc', 'rt-trunc']]) },
      sessionStateByRuntimeIdRef: states,
      updateSessionState: update
    })

    await sessionTileDelegate()!.resumeTile('stored-trunc', { refreshTranscript: true })
    const refreshed = states.current.get('rt-trunc')!
    vi.mocked(getOlderSessionMessages).mockReset()
    expect(refreshed.messages.some(message => message.id === `user-${sub}`)).toBe(false)
    expect(refreshed.messages.map(message => message.id)).toEqual([stream.id])
    expect(refreshed.messages[0]).toMatchObject({ pending: true, parts: stream.parts })
  })

  it('guards unanchored truncated tile merge on waiting results, user rows, ambiguity, and prose-only rows', async () => {
    const sub = '11111111-2222-4333-8444-555555555555'
    const runCase = async (
      streamParts: ClientSessionState['messages'][number]['parts'],
      messages: Record<string, unknown>[],
      idSuffix: string
    ) => {
      const stream = { id: `assistant-stream-${idSuffix}`, role: 'assistant' as const, pending: true, parts: streamParts }
      const initial = {
        ...createClientSessionState(`stored-${idSuffix}`, [
          { id: `user-${sub}`, role: 'user', parts: [textPart('run the release checks')] },
          stream
        ]),
        busy: true,
        streamId: stream.id
      }
      const states = { current: new Map<string, ClientSessionState>([[`rt-${idSuffix}`, initial]]) }
      const update = vi.fn((_id: string, updater: (state: ClientSessionState) => ClientSessionState) => {
        const next = updater(states.current.get(_id)!)
        states.current.set(_id, next)

        return next
      })
      vi.mocked(getLatestSessionMessages).mockResolvedValueOnce({
        session_id: `stored-${idSuffix}`,
        messages,
        pagination: { limit: 120, offset: 0, order: 'latest', returned: messages.length, has_more: false }
      } as never)
      vi.mocked(getOlderSessionMessages).mockResolvedValue({ session_id: `stored-${idSuffix}`, messages: [] } as never)
      renderTile(vi.fn(), {
        runtimeIdByStoredSessionIdRef: { current: new Map([[`stored-${idSuffix}`, `rt-${idSuffix}`]]) },
        sessionStateByRuntimeIdRef: states,
        updateSessionState: update
      })
      await sessionTileDelegate()!.resumeTile(`stored-${idSuffix}`, { refreshTranscript: true })
      vi.mocked(getOlderSessionMessages).mockReset()

      return states.current.get(`rt-${idSuffix}`)!.messages
    }

    const c1Done = { type: 'tool-call' as const, toolCallId: 'c1', toolName: 'terminal', args: {}, argsText: '{}', result: 'ok' }
    const c2Wait = { type: 'tool-call' as const, toolCallId: 'c2', toolName: 'terminal', args: {}, argsText: '{}' }
    const c2Done = { ...c2Wait, result: 'done' }
    const storedTool = (id: number, callId: string, result: string) => [
      { id, role: 'assistant', content: '', timestamp: id, tool_calls: [{ id: callId, type: 'function', function: { name: 'terminal', arguments: '{}' } }] },
      { id: id + 1, role: 'tool', content: result, tool_call_id: callId, tool_name: 'terminal', timestamp: id + 1 }
    ]

    // 1. Backfills finished REST result when WS still shows c2 waiting.
    const backfilled = await runCase([c1Done, c2Wait], storedTool(200, 'c2', 'done'), 'bf')
    expect(backfilled.map(message => message.id)).toEqual(['assistant-stream-bf'])
    expect(backfilled[0].parts).toEqual([c1Done, expect.objectContaining({ toolCallId: 'c2', result: 'done' })])

    // 2. Does not merge into an unanchored fold when persisted still carries a user row.
    const withUser = await runCase(
      [c1Done, c2Done],
      [{ id: 190, role: 'user', content: 'earlier prompt', timestamp: 190 }, ...storedTool(200, 'c2', 'done')],
      'usr'
    )
    expect(withUser.filter(message => message.role === 'assistant').map(message => message.id)).toEqual([
      expect.not.stringContaining('assistant-stream-'),
      'assistant-stream-usr'
    ])

    // 3. Does not merge arbitrarily when two separate folds on the prompt-less page match.
    const ambiguous = await runCase(
      [c1Done, c2Done],
      [...storedTool(200, 'c1', 'ok'), { id: 205, role: 'system', content: 'notice', timestamp: 205 }, ...storedTool(210, 'c2', 'done')],
      'amb'
    )
    expect(ambiguous.filter(message => message.id === 'assistant-stream-amb')).toHaveLength(1)
    expect(ambiguous.filter(message => message.role === 'assistant')).toHaveLength(3)

    // 4. Does not promote an unanchored older prose-identical row into stream.id by ordinal.
    const prose = await runCase([textPart('Done.')], [{ id: 150, role: 'assistant', content: 'Done.', timestamp: 150 }], 'prose')
    expect(prose.filter(message => message.id === 'assistant-stream-prose')).toHaveLength(1)
    expect(prose.some(message => message.rowId === 150 && message.id !== 'assistant-stream-prose')).toBe(true)
  })

  it('anchors a warm tile stream by submissionId when the same prompt text appears twice', async () => {
    const sub = '11111111-2222-4333-8444-555555555555'
    const stream = {
      id: 'assistant-stream-repeat',
      role: 'assistant' as const,
      pending: true,
      parts: [textPart('Running')]
    }
    const initial = {
      ...createClientSessionState('stored-repeat', [
        { id: 'u-1', role: 'user', rowId: 1, parts: [textPart("run the release checks")] },
        { id: 'a-2', role: 'assistant', rowId: 2, parts: [textPart('First done')] },
        { id: `user-${sub}`, role: 'user', parts: [textPart("run the release checks")] },
        stream
      ]),
      busy: true,
      streamId: stream.id
    }
    const states = { current: new Map<string, ClientSessionState>([['rt-repeat', initial]]) }
    const update = vi.fn((_id: string, updater: (state: ClientSessionState) => ClientSessionState) => {
      const next = updater(states.current.get(_id)!)
      states.current.set(_id, next)

      return next
    })

    vi.mocked(getLatestSessionMessages).mockResolvedValueOnce({
      session_id: 'stored-repeat',
      messages: [
        { id: 1, role: 'user', content: "run the release checks", timestamp: 1, display_metadata: { submission_id: 'old' } },
        { id: 2, role: 'assistant', content: 'First done', timestamp: 2 },
        { id: 3, role: 'user', content: "run the release checks", timestamp: 3, display_metadata: { submission_id: sub } },
        { id: 4, role: 'assistant', content: 'Running now', timestamp: 4 }
      ]
    } as never)

    renderTile(vi.fn(), {
      runtimeIdByStoredSessionIdRef: { current: new Map([['stored-repeat', 'rt-repeat']]) },
      sessionStateByRuntimeIdRef: states,
      updateSessionState: update
    })

    await sessionTileDelegate()!.resumeTile('stored-repeat', { refreshTranscript: true })
    const refreshed = states.current.get('rt-repeat')!
    expect(refreshed.messages.filter(message => message.role === 'user')).toHaveLength(2)
    expect(
      refreshed.messages
        .filter(message => message.role === 'assistant')
        .map(message => [message.id, message.parts.map(part => ('text' in part ? part.text : '')).join('')])
    ).toEqual([
      [expect.any(String), 'First done'],
      [stream.id, 'Running now']
    ])
  })

  it('preserves finished REST tool results when anchoring a prose-less tool-only tile stream', async () => {
    const sub = '11111111-2222-4333-8444-555555555555'
    const stream = {
      id: 'assistant-stream-tools',
      role: 'assistant' as const,
      pending: true,
      parts: [{ type: 'tool-call' as const, toolCallId: 'c1', toolName: 'terminal', args: {}, argsText: '{}' }]
    }
    const initial = {
      ...createClientSessionState('stored-tools', [
        { id: 'u-1', role: 'user', rowId: 1, parts: [textPart('run the release checks')] },
        { id: 'a-2', role: 'assistant', rowId: 2, parts: [textPart('First done')] },
        { id: `user-${sub}`, role: 'user', parts: [textPart('run the release checks')] },
        stream
      ]),
      busy: true,
      streamId: stream.id
    }
    const states = { current: new Map<string, ClientSessionState>([['rt-tools', initial]]) }
    const update = vi.fn((_id: string, updater: (state: ClientSessionState) => ClientSessionState) => {
      const next = updater(states.current.get(_id)!)
      states.current.set(_id, next)

      return next
    })

    vi.mocked(getLatestSessionMessages).mockResolvedValueOnce({
      session_id: 'stored-tools',
      messages: [
        { id: 1, role: 'user', content: 'run the release checks', timestamp: 1, display_metadata: { submission_id: 'old' } },
        { id: 2, role: 'assistant', content: 'First done', timestamp: 2 },
        { id: 3, role: 'user', content: 'run the release checks', timestamp: 3, display_metadata: { submission_id: sub } },
        {
          id: 4,
          role: 'assistant',
          content: '',
          timestamp: 4,
          tool_calls: [{ id: 'c1', type: 'function', function: { name: 'terminal', arguments: '{}' } }]
        },
        { id: 5, role: 'tool', content: 'passed', tool_call_id: 'c1', tool_name: 'terminal', timestamp: 5 }
      ]
    } as never)

    renderTile(vi.fn(), {
      runtimeIdByStoredSessionIdRef: { current: new Map([['stored-tools', 'rt-tools']]) },
      sessionStateByRuntimeIdRef: states,
      updateSessionState: update
    })

    await sessionTileDelegate()!.resumeTile('stored-tools', { refreshTranscript: true })
    const reply = states.current.get('rt-tools')!.messages.find(message => message.id === stream.id)
    expect(reply?.parts.find(part => part.type === 'tool-call' && part.toolCallId === 'c1')).toMatchObject({
      result: 'passed'
    })

    // Concurrent resume: REST finishes c1 while the socket appends c2 with c1 still waiting.
    states.current.set('rt-tools', initial)
    let release!: (value: never) => void
    let started!: () => void
    const fetching = new Promise<void>(resolve => {
      started = resolve
    })
    vi.mocked(getLatestSessionMessages).mockImplementationOnce(() => {
      started()

      return new Promise(resolve => {
        release = resolve
      })
    })
    const refreshing = sessionTileDelegate()!.resumeTile('stored-tools', { refreshTranscript: true })
    await fetching
    states.current.set('rt-tools', {
      ...initial,
      messages: [
        ...initial.messages.slice(0, 3),
        {
          ...stream,
          parts: [
            ...stream.parts,
            { type: 'tool-call' as const, toolCallId: 'c2', toolName: 'terminal', args: {}, argsText: '{}' }
          ]
        }
      ]
    })
    release({
      session_id: 'stored-tools',
      messages: [
        { id: 1, role: 'user', content: 'run the release checks', timestamp: 1, display_metadata: { submission_id: 'old' } },
        { id: 2, role: 'assistant', content: 'First done', timestamp: 2 },
        { id: 3, role: 'user', content: 'run the release checks', timestamp: 3, display_metadata: { submission_id: sub } },
        {
          id: 4,
          role: 'assistant',
          content: '',
          timestamp: 4,
          tool_calls: [{ id: 'c1', type: 'function', function: { name: 'terminal', arguments: '{}' } }]
        },
        { id: 5, role: 'tool', content: 'passed', tool_call_id: 'c1', tool_name: 'terminal', timestamp: 5 }
      ]
    } as never)
    await refreshing
    const concurrent = states.current.get('rt-tools')!.messages.find(message => message.id === stream.id)
    expect(concurrent?.parts.find(part => part.type === 'tool-call' && part.toolCallId === 'c1')).toMatchObject({
      result: 'passed'
    })
    expect(concurrent?.parts.map(part => (part.type === 'tool-call' ? part.toolCallId : part.type))).toEqual([
      'c1',
      'c2'
    ])
  })

  it('branches a tile from the live message array that rendered the clicked action', async () => {
    const messages = [
      { id: 'q1', role: 'user' as const, parts: [{ type: 'text' as const, text: 'question one' }] },
      { id: 'a1', role: 'assistant' as const, parts: [{ type: 'text' as const, text: 'answer one' }] },
      { id: 'q2', role: 'user' as const, parts: [{ type: 'text' as const, text: 'question two' }] }
    ]

    const state = { ...createClientSessionState('stored-x', messages), cwd: '/repo' }
    const branchLoadedSession = vi.fn(async () => true)

    renderTile(vi.fn(), {
      branchLoadedSession,
      sessionStateByRuntimeIdRef: { current: new Map([['runtime-x', state]]) }
    })

    await expect(sessionTileDelegate()!.branchSessionAtMessage('stored-x', 'runtime-x', 'a1')).resolves.toBe(true)
    expect(branchLoadedSession).toHaveBeenCalledWith({
      cwd: '/repo',
      messageId: 'a1',
      messages,
      runtimeId: 'runtime-x',
      storedSessionId: 'stored-x'
    })
  })

  it('does not branch when the clicked tile no longer has live state', async () => {
    const branchLoadedSession = vi.fn(async () => true)

    renderTile(vi.fn(), { branchLoadedSession })

    await expect(sessionTileDelegate()!.branchSessionAtMessage('stored-x', 'runtime-gone', 'a1')).resolves.toBe(false)
    expect(branchLoadedSession).not.toHaveBeenCalled()
  })
})

describe('useSessionTileDelegate switchSessionModel', () => {
  it('answers applied only after a guarded target is confirmed, and never on "keep current model"', async () => {
    const asked = { key: 'model', session_id: 'rt-1', value: 'example/model-a --provider nous --session' }

    const requestGateway = vi.fn(async (_method: string, params: Record<string, unknown>) =>
      params.confirm_expensive_model ? {} : { confirm_message: 'Large model', confirm_required: true }
    )

    renderTile(requestGateway)
    const switchSessionModel = sessionTileDelegate()!.switchSessionModel!

    vi.mocked(confirm).mockResolvedValueOnce(false)
    await expect(switchSessionModel('rt-1', 'example/model-a', 'nous')).resolves.toBe(false)
    expect(requestGateway).toHaveBeenCalledTimes(1)
    expect(requestGateway).toHaveBeenCalledWith('config.set', asked)

    vi.mocked(confirm).mockResolvedValueOnce(true)
    await expect(switchSessionModel('rt-1', 'example/model-a', 'nous')).resolves.toBe(true)
    expect(requestGateway).toHaveBeenLastCalledWith('config.set', { ...asked, confirm_expensive_model: true })
  })
})

describe('useSessionTileDelegate retireBusyClaim', () => {
  it('retires a stale busy claim through the session-state write path (#93059)', () => {
    const busyState = {
      awaitingResponse: true,
      busy: true,
      messages: [{ id: 'm1', pending: true }],
      storedSessionId: 'stored-d',
      turnLive: true,
      turnStartedAt: 1_000
    }

    const sessionStateByRuntimeIdRef = { current: new Map([['runtime-dead', busyState]]) }
    const updateSessionState = vi.fn()

    renderTile(
      vi.fn(async () => ({}) as never),
      { sessionStateByRuntimeIdRef, updateSessionState }
    )

    expect(sessionTileDelegate()!.retireBusyClaim!('runtime-dead')).toBe(true)
    expect(updateSessionState).toHaveBeenCalledWith('runtime-dead', expect.any(Function))

    // Retire the running claim and its clock; a pending bubble can remain
    // until the transcript is rehydrated from the recovered backend.
    const updater = updateSessionState.mock.calls[0][1] as (state: typeof busyState) => typeof busyState

    expect(updater(busyState)).toEqual({
      ...busyState,
      awaitingResponse: false,
      busy: false,
      turnLive: false,
      turnStartedAt: null
    })
  })

  it('reports a miss instead of minting a cache entry for a runtime it never held', () => {
    // No phantoms: updateSessionState mints a state for any id it is handed,
    // and prune never collects a transcript-less entry — so a miss must not
    // reach the write path; the store retires its own mirror instead.
    const idle = { awaitingResponse: false, busy: false, messages: [{ id: 'm1' }], storedSessionId: 'stored-e' }
    const sessionStateByRuntimeIdRef = { current: new Map([['runtime-idle', idle]]) }
    const updateSessionState = vi.fn()

    renderTile(
      vi.fn(async () => ({}) as never),
      { sessionStateByRuntimeIdRef, updateSessionState }
    )

    expect(sessionTileDelegate()!.retireBusyClaim!('runtime-unknown')).toBe(false)
    expect(sessionTileDelegate()!.retireBusyClaim!('runtime-idle')).toBe(false)
    expect(updateSessionState).not.toHaveBeenCalled()
  })
})

describe('useSessionTileDelegate interruptSession', () => {
  beforeEach(() => {
    setSessions([])
  })

  afterEach(async () => {
    setSessions([])
    const { clearSessionRecentlyInterrupted } = await import('../../session/hooks/use-prompt-actions/utils')
    clearSessionRecentlyInterrupted()
  })

  it('marks the session recently interrupted so a quick tile edit/resend still interrupt-firsts (#83855)', async () => {
    const { isSessionRecentlyInterrupted } = await import('../../session/hooks/use-prompt-actions/utils')

    const requestGateway = vi.fn(async () => ({}) as never)

    renderTile(requestGateway)
    await sessionTileDelegate()!.interruptSession('runtime-tile-1')

    expect(requestGateway).toHaveBeenCalledWith('session.interrupt', { session_id: 'runtime-tile-1' })
    // Same 3s cooldown the primary chat's Stop sets: busy reads false while the
    // gateway winds down, so the rewind path must still interrupt-first.
    expect(isSessionRecentlyInterrupted('runtime-tile-1')).toBe(true)
  })
})

describe('useSessionTileDelegate send from a tile behind the stored transcript', () => {
  const storedId = 'stored-tile-peer'
  const runtimeId = 'rt-tile-peer'

  beforeEach(() => {
    setSessions([])
    $notifications.set([])
    vi.mocked(getLatestSessionMessages).mockReset()
    vi.mocked(getLatestSessionMessages).mockImplementation(async () => ({ messages: [], session_id: storedId }))
  })

  afterEach(() => {
    setSessions([])
    $notifications.set([])
  })

  it('submits without a pre-send transcript read or a warning when a peer window advanced the chat (#65047)', async () => {
    setSessions([row({ id: storedId, profile: 'work-vps' })])
    vi.mocked(getLatestSessionMessages).mockResolvedValue({
      session_id: storedId,
      messages: [
        { content: 'a', role: 'user', timestamp: 1 },
        { content: 'b', role: 'assistant', timestamp: 2 },
        { content: 'c', role: 'user', timestamp: 3 },
        { content: 'd', role: 'assistant', timestamp: 4 }
      ]
    })

    const behind = createClientSessionState(storedId, [
      { id: 'u1', role: 'user', parts: [textPart('a')] },
      { id: 'a1', role: 'assistant', parts: [textPart('b')] }
    ])

    const requestGateway = vi.fn(async () => ({}) as never)

    renderTile(requestGateway, {
      runtimeIdByStoredSessionIdRef: { current: new Map([[storedId, runtimeId]]) },
      sessionStateByRuntimeIdRef: { current: new Map([[runtimeId, behind]]) }
    })

    await sessionTileDelegate()!.submitToSession(runtimeId, 'tile send from behind')

    expect(requestGatewayForProfile).toHaveBeenCalledWith(
      'work-vps',
      'prompt.submit',
      { session_id: runtimeId, text: 'tile send from behind' },
      1_800_000,
      undefined
    )
    expect(getLatestSessionMessages).not.toHaveBeenCalled()
    expect($notifications.get().some(note => note.kind === 'warning')).toBe(false)
  })
})

describe('useSessionTileDelegate submitToSession', () => {
  beforeEach(() => {
    setSessions([])
    // A leftover mockResolvedValueOnce on getLatestSessionMessages from an
    // earlier describe leaks into this suite's full-file run, so reset the
    // mock and restore its default empty-transcript implementation (same
    // pattern as the #65047 describe above).
    vi.mocked(getLatestSessionMessages).mockReset()
    vi.mocked(getLatestSessionMessages).mockImplementation(async () => ({ messages: [], session_id: '' }))
  })

  afterEach(() => {
    setSessions([])
  })

  it('returns the accepted runtime and its stored binding', async () => {
    setSessions([row({ id: 'stored-submit', profile: 'default' })])

    const state = { busy: false, messages: [{ id: 'm1' }], storedSessionId: 'stored-submit' }
    const runtimeIdByStoredSessionIdRef = { current: new Map([['stored-submit', 'runtime-dead']]) }
    const sessionStateByRuntimeIdRef = { current: new Map([['runtime-dead', state]]) }
    // #92961: a known owner always routes through the profile router, even
    // 'default', never the ambient socket — so the routed seam carries the
    // failed submit, the recovery resume, and the retry.
    const routed = vi.mocked(requestGatewayForProfile)
    routed.mockReset()
    routed.mockImplementation(async (_profile: string, method: string) => {
      if (method === 'prompt.submit') {
        return {} as never
      }

      if (method === 'session.resume') {
        return { session_id: 'runtime-recovered' } as never
      }

      throw new Error(`unexpected gateway method: ${method}`)
    })

    let promptAttempts = 0
    routed.mockImplementationOnce(async () => {
      promptAttempts += 1
      throw new Error('session not found')
    })

    renderTile(vi.fn(), { runtimeIdByStoredSessionIdRef, sessionStateByRuntimeIdRef })
    const delegate = sessionTileDelegate()!

    const recovered = await delegate.submitToSession('runtime-dead', 'Send from Quick Entry')
    expect(recovered).toEqual({
      runtimeSessionId: 'runtime-recovered',
      storedSessionId: 'stored-submit'
    })

    const accepted = await delegate.submitToSession('runtime-recovered', 'Send again')
    expect(accepted).toEqual({
      runtimeSessionId: 'runtime-recovered',
      storedSessionId: 'stored-submit'
    })
    expect(promptAttempts).toBe(1)
    expect(runtimeIdByStoredSessionIdRef.current.get('stored-submit')).toBe('runtime-recovered')
    expect(routed).toHaveBeenNthCalledWith(
      1,
      'default',
      'prompt.submit',
      { session_id: 'runtime-dead', text: 'Send from Quick Entry' },
      PROMPT_SUBMIT_REQUEST_TIMEOUT_MS,
      undefined
    )
    expect(routed).toHaveBeenNthCalledWith(
      2,
      'default',
      'session.resume',
      {
        session_id: 'stored-submit',
        source: 'desktop',
        omit_messages: true,
        profile: 'default'
      },
      undefined,
      undefined
    )
    expect(routed).toHaveBeenNthCalledWith(
      3,
      'default',
      'prompt.submit',
      { session_id: 'runtime-recovered', text: 'Send from Quick Entry' },
      PROMPT_SUBMIT_REQUEST_TIMEOUT_MS,
      undefined
    )
    expect(routed).toHaveBeenNthCalledWith(
      4,
      'default',
      'prompt.submit',
      { session_id: 'runtime-recovered', text: 'Send again' },
      PROMPT_SUBMIT_REQUEST_TIMEOUT_MS,
      undefined
    )
  })
})

describe('useSessionTileDelegate read-only cron run (#88443)', () => {
  const storedId = 'cron_job-1_20260929_120000'
  const runtimeId = 'rt-cron-run'

  beforeEach(() => {
    setSessions([])
    $notifications.set([])
    $cronRunReadOnlyVerdicts.set(new Map())
    vi.mocked(requestGatewayForProfile).mockClear()
    vi.mocked(getLatestSessionMessages).mockReset()
    vi.mocked(getLatestSessionMessages).mockImplementation(async () => ({ messages: [], session_id: storedId }))
    vi.mocked(getSession).mockReset()
  })

  afterEach(() => {
    setSessions([])
    $notifications.set([])
    $cronRunReadOnlyVerdicts.set(new Map())
  })

  const submitIntoRun = async (text: string) => {
    const requestGateway = vi.fn(async () => ({}) as never)

    renderTile(requestGateway, {
      runtimeIdByStoredSessionIdRef: { current: new Map([[storedId, runtimeId]]) },
      sessionStateByRuntimeIdRef: { current: new Map([[runtimeId, createClientSessionState(storedId, [])]]) }
    })

    await sessionTileDelegate()!.submitToSession(runtimeId, text)

    return requestGateway
  }

  const promptSubmitted = (text: string) =>
    vi
      .mocked(requestGatewayForProfile)
      .mock.calls.some(call => call[1] === 'prompt.submit' && (call[2] as { text?: string })?.text === text)

  // A tile holding a run the scheduler no longer owns (never closed) must
  // honour the same gate as the primary chat's `submit` — including a tile
  // restored after a restart, which no Cron surface ever evaluated.
  it('refuses a send into a never-closed run the scheduler does not own', async () => {
    setSessions([row({ id: storedId, profile: 'work-vps', source: 'cron' })])
    vi.mocked(getSession).mockResolvedValue(
      row({ ended_at: null, id: storedId, scheduler_owned: false, source: 'cron' })
    )

    const requestGateway = await submitIntoRun('into the dead cron session')

    expect(getSession).toHaveBeenCalledWith(storedId, expect.anything())
    expect(requestGateway).not.toHaveBeenCalledWith('prompt.submit', expect.anything(), expect.anything())
    expect(promptSubmitted('into the dead cron session')).toBe(false)
    expect($notifications.get().some(note => note.kind === 'info')).toBe(true)
  })

  // The review's blocker: a run marked read-only while it looked idle (a long
  // tool call) must not stay locked once the authoritative row says the
  // scheduler still owns it.
  it('re-evaluates a stale read-only verdict and sends once the run is owned', async () => {
    setSessions([row({ id: storedId, profile: 'work-vps', source: 'cron' })])
    recordCronRunVerdict(storedId, true)
    vi.mocked(getSession).mockResolvedValue(
      row({ ended_at: null, id: storedId, scheduler_owned: true, source: 'cron' })
    )

    await submitIntoRun('still running, send it')

    expect(promptSubmitted('still running, send it')).toBe(true)
    expect($notifications.get().some(note => note.kind === 'info')).toBe(false)
  })
})

describe('useSessionTileDelegate sent-message count', () => {
  beforeEach(() => noteSentMessage.mockClear())

  // A sent message (and a newcomer's first one) is one the backend took: a refused send spends nothing.
  it('counts a tile send only once prompt.submit acknowledges it', async () => {
    const refused = vi.fn(async () => {
      throw new Error('session busy')
    })

    renderTile(refused)
    await expect(sessionTileDelegate()!.submitToSession('runtime-loose', 'refused send')).rejects.toThrow()
    expect(noteSentMessage).not.toHaveBeenCalled()

    renderTile(vi.fn(async () => ({}) as never))
    await sessionTileDelegate()!.submitToSession('runtime-loose', 'accepted send')
    expect(noteSentMessage).toHaveBeenCalledExactlyOnceWith('sessions')
  })
})

describe('resumeTile revision fence', () => {
  it('does not let a delayed lower-revision tile resume overwrite a newer event route while preserving transcript', async () => {
    setSessions([row({ id: 'stored-stale-resume', profile: 'default' })])

    const newerState = {
      ...createClientSessionState('stored-stale-resume', []),
      fast: false,
      model: 'model-new',
      modelRevision: 7,
      provider: 'provider-new',
      reasoningEffort: 'high',
      reasoningEffortWire: 'high',
      revision: 7
    }

    const runtimeIdByStoredSessionIdRef = { current: new Map([['stored-stale-resume', 'runtime-stale-resume']]) }

    const states = {
      current: new Map<string, ReturnType<typeof createClientSessionState>>([['runtime-stale-resume', newerState]])
    }

    const update = vi.fn(
      (
        id: string,
        updater: (state: ReturnType<typeof createClientSessionState>) => ReturnType<typeof createClientSessionState>
      ) => {
        const next = updater(states.current.get(id) ?? createClientSessionState('stored-stale-resume', []))
        states.current.set(id, next)

        return next
      }
    )

    $sessionTiles.set([{ runtimeId: 'runtime-stale-resume', storedSessionId: 'stored-stale-resume' }] as never)
    vi.mocked(requestGatewayForProfile).mockResolvedValueOnce({
      info: {
        fast: true,
        model: 'model-old',
        provider: 'provider-old',
        reasoning_effort: 'low',
        reasoning_effort_wire: 'low',
        revision: 5
      },
      messages: [{ content: 'persisted reply', role: 'assistant' }],
      resumed: 'stored-stale-resume',
      running: false,
      session_id: 'runtime-stale-resume'
    } as never)

    renderTile(vi.fn() as never, {
      runtimeIdByStoredSessionIdRef,
      sessionStateByRuntimeIdRef: states as never,
      updateSessionState: update as never
    })

    await sessionTileDelegate()!.resumeTile('stored-stale-resume', { authoritativeSnapshot: true })

    expect(states.current.get('runtime-stale-resume')).toMatchObject({
      fast: false,
      model: 'model-new',
      modelRevision: 7,
      provider: 'provider-new',
      reasoningEffort: 'high',
      reasoningEffortWire: 'high',
      revision: 7
    })
    expect(states.current.get('runtime-stale-resume')?.messages).toHaveLength(1)
  })

  it('keeps an in-flight tile pick painted when a replay-gap resume answers with the pre-pick route', async () => {
    setSessions([row({ id: 'stored-pick-resume', profile: 'default' })])
    const routeA = { model: 'model-a', provider: 'provider-a' }
    const routeB = { model: 'model-b', provider: 'provider-b' }
    const composerSelection = { ...routeA, source: 'default' as const }

    // The tile's own pick of B from A@5 is still in flight (session-tile keys it by its owner route).
    const pickKey = modelPickKey('runtime-pick-resume', undefined, undefined)

    const token = beginModelPick(
      pickKey,
      { composerSelection, ...routeA, reasoningEffortWire: 'high' },
      { composerSelection, ...routeB, reasoningEffortWire: '' },
      5
    )

    const paintedB = {
      ...createClientSessionState('stored-pick-resume', []),
      ...routeB,
      modelRevision: 5,
      reasoningEffort: 'high',
      reasoningEffortWire: '',
      revision: 5
    }

    const runtimeIdByStoredSessionIdRef = { current: new Map([['stored-pick-resume', 'runtime-pick-resume']]) }

    const states = {
      current: new Map<string, ReturnType<typeof createClientSessionState>>([['runtime-pick-resume', paintedB]])
    }

    const update = vi.fn(
      (
        id: string,
        updater: (state: ReturnType<typeof createClientSessionState>) => ReturnType<typeof createClientSessionState>
      ) => {
        const next = updater(states.current.get(id) ?? createClientSessionState('stored-pick-resume', []))
        states.current.set(id, next)

        return next
      }
    )

    $sessionTiles.set([{ runtimeId: 'runtime-pick-resume', storedSessionId: 'stored-pick-resume' }] as never)
    vi.mocked(requestGatewayForProfile).mockResolvedValueOnce({
      info: { ...routeA, reasoning_effort: 'high', reasoning_effort_wire: 'high', revision: 5 },
      messages: [{ content: 'persisted reply', role: 'assistant' }],
      resumed: 'stored-pick-resume',
      running: false,
      session_id: 'runtime-pick-resume'
    } as never)

    renderTile(vi.fn() as never, {
      runtimeIdByStoredSessionIdRef,
      sessionStateByRuntimeIdRef: states as never,
      updateSessionState: update as never
    })

    try {
      await sessionTileDelegate()!.resumeTile('stored-pick-resume', { authoritativeSnapshot: true })

      expect(states.current.get('runtime-pick-resume')).toMatchObject({ ...routeB, revision: 5 })
      expect(states.current.get('runtime-pick-resume')?.messages).toHaveLength(1)
    } finally {
      settleModelPick(pickKey, token, true)
    }
  })
})

describe('a chat a tile opened or Quick Entry reached alerts on completion while Desktop is unfocused', () => {
  const notify = vi.fn(async () => true)

  const turnDone = (sessionId: string) => dispatchNativeNotification({ kind: 'turnDone', sessionId, title: 'done' })

  beforeEach(() => {
    setSessions([])
    __resetTrackedDesktopChatSessionsForTests()
    __resetNativeNotifyBaselineForTests()
    setNativeNotifyEnabled(true)
    setNativeNotifyKind('turnDone', true)
    notify.mockClear()
    window.hermesDesktop = { notify, notifySupported: () => Promise.resolve(true) } as never
    // The main chat shows something else, and Desktop is behind another app.
    $activeSessionId.set('rt-main')
    vi.spyOn(document, 'hasFocus').mockReturnValue(false)
    vi.mocked(getLatestSessionMessages).mockReset()
    vi.mocked(getLatestSessionMessages).mockImplementation(async () => ({ messages: [], session_id: '' }))
  })

  afterEach(() => {
    setSessions([])
    __resetTrackedDesktopChatSessionsForTests()
    $activeSessionId.set(null)
    delete (window as { hermesDesktop?: unknown }).hermesDesktop
    vi.restoreAllMocks()
  })

  it('resuming an already-running secondary tile tracks its runtime without touching the main chat', async () => {
    const running = {
      ...createClientSessionState('stored-tile', [{ id: 'u1', role: 'user', parts: [textPart('go')] }]),
      busy: true
    }

    renderTile(vi.fn(async () => ({}) as never), {
      runtimeIdByStoredSessionIdRef: { current: new Map([['stored-tile', 'rt-tile']]) },
      sessionStateByRuntimeIdRef: { current: new Map([['rt-tile', running]]) }
    })

    expect(turnDone('rt-tile')).toBe(false)
    expect(await sessionTileDelegate()!.resumeTile('stored-tile')).toBe('rt-tile')
    expect($activeSessionId.get()).toBe('rt-main')
    expect(turnDone('rt-tile')).toBe(true)
    // A gateway session no tile or send of this window touched stays quiet.
    expect(turnDone('busy-bot-session')).toBe(false)
    expect(notify).toHaveBeenCalledTimes(1)
  })

  it('a Quick Entry send tracks the runtime that accepted it, including a recovered one', async () => {
    setSessions([row({ id: 'stored-qe', profile: 'default' })])
    const state = { busy: false, messages: [{ id: 'm1' }], storedSessionId: 'stored-qe' }
    const routed = vi.mocked(requestGatewayForProfile)
    routed.mockReset()
    routed.mockImplementation(async (_profile: string, method: string) =>
      method === 'session.resume' ? ({ session_id: 'rt-qe-recovered' } as never) : ({} as never)
    )
    routed.mockImplementationOnce(async () => {
      throw new Error('session not found')
    })

    renderTile(vi.fn(), {
      runtimeIdByStoredSessionIdRef: { current: new Map([['stored-qe', 'rt-qe-dead']]) },
      sessionStateByRuntimeIdRef: { current: new Map([['rt-qe-dead', state]]) }
    })

    const accepted = await sessionTileDelegate()!.submitToSession('rt-qe-dead', 'Send from Quick Entry')
    expect(accepted.runtimeSessionId).toBe('rt-qe-recovered')
    expect($activeSessionId.get()).toBe('rt-main')
    expect(turnDone('rt-qe-recovered')).toBe(true)
    expect(turnDone('busy-bot-session')).toBe(false)
    expect(notify).toHaveBeenCalledTimes(1)
  })
})
