// @vitest-environment jsdom
import { act, cleanup, renderHook, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { useRuntimeMessageRepository } from '@/app/chat/runtime-repository'
import { graftRefreshedTailOntoBackfill } from '@/app/chat/transcript-backfill'
import {
  applyBranchVisibility,
  applyReloadOptimistic,
  planReload,
  rebindSurvivorRowIds
} from '@/app/session/hooks/use-prompt-actions/rewind'
import { markSessionCreatedThisRun } from '@/app/session/hooks/use-session-actions/created-this-run'
import { type ChatMessage, chatMessageText, toChatMessages } from '@/lib/chat-messages'
import { createClientSessionState } from '@/lib/chat-runtime'
import { useIncrementalExternalStoreRuntime } from '@/lib/incremental-external-store-runtime'
import { sessionListFingerprint, sessionMessagesSignature } from '@/lib/session-signatures'
import { $changeEventsAvailable, notifyProjectsChanged, notifySessionsChanged, resetLiveSync } from '@/store/live-sync'
import {
  $activeSessionId,
  $selectedStoredSessionId,
  _resetSessionOwnerHintsForTests,
  setBusy,
  setCronSessions,
  setMessagingSessions,
  setSessionOwnerHint,
  setSessions
} from '@/store/session'
import {
  $attentionSessionIds,
  $sessionStates,
  $sessionTiles,
  $stalledSessionIds,
  $workingSessionIds,
  clearAllSessionStates,
  publishSessionState,
  SESSION_WATCHDOG_TIMEOUT_MS
} from '@/store/session-states'
import {
  clearTranscriptTailPaging,
  recordTranscriptBackfillPage,
  recordTranscriptTail,
  rewindTranscriptTail,
  transcriptTailState
} from '@/store/transcript-tail'
import { makeSessionInfo } from '@/test/session-info'

import {
  type ActiveTranscriptRefreshDeps,
  hydrateStoredSessionTranscript,
  reconcileActiveTranscript,
  reconcileTileTranscripts as reconcileTileTranscriptsForTest,
  rehydrateLiveSessionStatuses,
  resetTypingActivityTracking,
  resolveActiveTranscriptSession,
  TRANSCRIPT_RETURN_REFRESH_MIN_GAP_MS,
  useBackgroundSync
} from './use-background-sync'

vi.mock('@/hermes', async importOriginal => ({
  ...(await importOriginal()),
  getLatestSessionMessages: vi.fn(),
  getOlderSessionMessages: vi.fn()
}))

vi.mock('@/store/projects', async importOriginal => ({
  ...(await importOriginal()),
  refreshProjectTree: vi.fn(async () => undefined),
  refreshProjects: vi.fn(async () => undefined)
}))

const { getLatestSessionMessages, getOlderSessionMessages } = await import('@/hermes')
const { refreshProjectTree, refreshProjects } = await import('@/store/projects')

const ACTIVE_RUNTIME_ID = 'runtime-active'
const ACTIVE_STORED_ID = 'stored-active'
const TAIL_CAPTURE_OPT = expect.objectContaining({ tailCapture: expect.objectContaining({ capture: expect.any(Function) }) })
const PASSIVE_TAIL_CAPTURE_OPT = expect.objectContaining({
  passive: true,
  tailCapture: expect.objectContaining({ capture: expect.any(Function) })
})

function transcript(
  answer: string,
  sessionId = ACTIVE_STORED_ID
): Awaited<ReturnType<typeof getLatestSessionMessages>> {
  return {
    messages: [
      { content: 'question', role: 'user', timestamp: 1 },
      { content: answer, role: 'assistant', timestamp: 2 }
    ],
    session_id: sessionId
  }
}

function makeRefresh(resolveSession: ActiveTranscriptRefreshDeps['resolveSession'] = () => ({ profile: 'default' })) {
  const activeSessionIdRef = { current: ACTIVE_RUNTIME_ID as string | null }
  const selectedStoredSessionIdRef = { current: ACTIVE_STORED_ID as string | null }
  const busyRef = { current: false }
  const requestSequenceRef = { current: 0 }
  const signatureRef = { current: new Map<string, string>() }
  const state = createClientSessionState(ACTIVE_STORED_ID)
  const states = new Map([[ACTIVE_RUNTIME_ID, state]])

  const updateSessionStateRef = {
    updateSessionState: vi.fn((sessionId: string, updater: (value: typeof state) => typeof state) => {
      const next = updater(states.get(sessionId) ?? createClientSessionState(ACTIVE_STORED_ID))
      states.set(sessionId, next)

      return next
    })
  }

  const { updateSessionState } = updateSessionStateRef

  const refresh = () =>
    reconcileActiveTranscript({
      activeSessionIdRef,
      busyRef,
      requestSequenceRef,
      resolveSession,
      selectedStoredSessionIdRef,
      signatureRef,
      updateSessionState
    })

  return { activeSessionIdRef, busyRef, refresh, selectedStoredSessionIdRef, state, states, updateSessionState }
}

function useSyncHarness({
  activeIsMessaging = false,
  activeSessionId,
  activeStoredSessionId,
  gatewayState = 'open',
  refreshActiveTranscript,
  refreshCronJobs = vi.fn()
}: {
  activeIsMessaging?: boolean
  activeSessionId: string | null
  activeStoredSessionId: string | null
  gatewayState?: string
  refreshActiveTranscript: () => Promise<void>
  refreshCronJobs?: () => Promise<unknown> | unknown
}) {
  const updateSessionState: Parameters<typeof useBackgroundSync>[0]['updateSessionState'] = vi.fn(
    (sessionId, updater) => {
      const current = {} as Parameters<typeof updater>[0]

      return updater(current)
    }
  )

  useBackgroundSync({
    activeConnectionId: 'local',
    activeGatewayProfile: 'default',
    activeIsMessaging,
    activeSessionId,
    activeStoredSessionId,
    freshDraftReady: false,
    gatewayState,
    refreshActiveTranscript,
    refreshCronJobs,
    refreshCurrentModel: vi.fn(),
    refreshHermesConfig: vi.fn(),
    refreshMessagingSessions: vi.fn(),
    refreshSessions: vi.fn(),
    updateSessionState,
    requestGateway: vi.fn(async () => ({ sessions: [] })) as never
  })
}

type SyncOptions = {
  activeIsMessaging?: boolean
  activeSessionId?: null | string
  activeStoredSessionId?: null | string
  gatewayState?: string
  refreshCronJobs?: () => Promise<unknown> | unknown
}

function renderSync(refreshActiveTranscript: () => Promise<void>, options: SyncOptions = {}) {
  return renderHook(
    (props: SyncOptions) =>
      useSyncHarness({
        activeSessionId: ACTIVE_RUNTIME_ID,
        activeStoredSessionId: ACTIVE_STORED_ID,
        refreshActiveTranscript,
        ...props
      }),
    { initialProps: options }
  )
}

beforeEach(() => {
  // visiblePoll only ticks while the window is actively viewed; jsdom's
  // document.hasFocus() is not reliably true, so pin it for these tests.
  vi.spyOn(document, 'hasFocus').mockReturnValue(true)
})

afterEach(() => {
  cleanup()
  vi.clearAllTimers()
  vi.useRealTimers()
  resetLiveSync()
  $activeSessionId.set(null)
  $selectedStoredSessionId.set(null)
  setSessions([])
  setCronSessions([])
  setMessagingSessions([])
  setBusy(false)
  vi.clearAllMocks()
  vi.restoreAllMocks()
  clearAllSessionStates()
  $sessionTiles.set([])
  _resetSessionOwnerHintsForTests()
  resetTypingActivityTracking()
})

describe('resolveActiveTranscriptSession', () => {
  it('does not promote a different runtime tile into the active transcript owner', () => {
    const ownerRoute = { connectionId: 'local', profile: 'other-profile', mode: 'local' as const }
    // SAFETY: Ownership resolution reads only identity and profile fields; omitted session metadata is unused.
    setSessions([{ id: 'shared', profile: 'default', source: 'desktop' } as never])
    $sessionTiles.set([{ storedSessionId: 'shared', runtimeId: 'other-runtime', ownerRoute }])

    expect(resolveActiveTranscriptSession('shared', 'active-runtime')).toEqual({ profile: 'default' })
  })

  it('does not treat an ownerless active tile as corroboration for a stale hint', () => {
    // SAFETY: Ownership resolution reads only identity and profile fields; omitted session metadata is unused.
    setSessions([{ id: 'shared', profile: 'default', source: 'desktop' } as never])
    setSessionOwnerHint('shared', { connectionId: 'stale-connection', profile: 'stale-profile', mode: 'remote' })
    $sessionTiles.set([{ storedSessionId: 'shared', runtimeId: 'active-runtime' }])

    expect(resolveActiveTranscriptSession('shared', 'active-runtime')).toEqual({ profile: 'default' })
  })
})

describe('active transcript refresh', () => {
  beforeEach(() => {
    vi.mocked(getLatestSessionMessages).mockResolvedValue(transcript('answer') as never)
  })

  it('reconciles an idle tile while the main pane is busy', async () => {
    const runtimeId = 'runtime-idle-tile'
    const storedId = 'stored-idle-tile'
    const idleState = createClientSessionState(storedId)

    setBusy(true)
    publishSessionState(runtimeId, idleState)
    vi.mocked(getLatestSessionMessages).mockResolvedValue(transcript('idle tile update', storedId) as never)

    const updateSessionState = vi.fn((sessionId: string, updater: (state: typeof idleState) => typeof idleState) => {
      expect(sessionId).toBe(runtimeId)

      return updater(idleState)
    })

    await reconcileTileTranscriptsForTest({
      tiles: [{ runtimeId, storedSessionId: storedId }],
      requestSequenceRef: { current: 0 },
      signatureRef: { current: new Map() },
      updateSessionState
    })

    expect(getLatestSessionMessages).toHaveBeenCalledWith(storedId, undefined, PASSIVE_TAIL_CAPTURE_OPT)
    expect(updateSessionState).toHaveBeenCalledTimes(1)
  })

  it('skips a freshly minted, still-empty draft tile instead of 404ing on its unpersisted row (#123622)', async () => {
    const runtimeId = 'runtime-draft-tile-123622'
    const storedId = 'stored-draft-tile-123622'

    publishSessionState(runtimeId, createClientSessionState(storedId))
    markSessionCreatedThisRun(storedId)

    await reconcileTileTranscriptsForTest({
      tiles: [{ runtimeId, storedSessionId: storedId }],
      requestSequenceRef: { current: 0 },
      signatureRef: { current: new Map() },
      updateSessionState: vi.fn()
    })

    expect(getLatestSessionMessages).not.toHaveBeenCalled()
  })

  it('does not reconcile a busy tile when the main pane is idle', async () => {
    const runtimeId = 'runtime-busy-tile'
    const storedId = 'stored-busy-tile'
    const liveState = createClientSessionState(storedId)

    liveState.busy = true
    liveState.messages = [
      {
        id: 'live-assistant',
        parts: [{ text: 'streaming answer', type: 'text' }],
        pending: true,
        role: 'assistant'
      }
    ]
    publishSessionState(runtimeId, liveState)
    vi.mocked(getLatestSessionMessages).mockResolvedValue({ messages: [], session_id: storedId } as never)

    const updateSessionState = vi.fn()

    await reconcileTileTranscriptsForTest({
      tiles: [{ runtimeId, storedSessionId: storedId }],
      requestSequenceRef: { current: 0 },
      signatureRef: { current: new Map() },
      updateSessionState
    })

    expect(getLatestSessionMessages).not.toHaveBeenCalled()
    expect(updateSessionState).not.toHaveBeenCalled()
  })

  it('discards a tile snapshot when the tile closes during the read', async () => {
    const runtimeId = 'runtime-closing-tile'
    const storedId = 'stored-closing-tile'
    let resolveRead: (value: unknown) => void = () => undefined

    $sessionTiles.set([{ runtimeId, storedSessionId: storedId }])
    publishSessionState(runtimeId, createClientSessionState(storedId))
    vi.mocked(getLatestSessionMessages).mockReturnValueOnce(
      new Promise(resolve => {
        resolveRead = resolve
      }) as never
    )

    const updateSessionState = vi.fn()

    const reconcile = reconcileTileTranscriptsForTest({
      requestSequenceRef: { current: 0 },
      signatureRef: { current: new Map() },
      updateSessionState
    })

    $sessionTiles.set([])
    resolveRead(transcript('stale tile answer', storedId))
    await reconcile

    expect(updateSessionState).not.toHaveBeenCalled()
  })

  it('isolates tile transcript reads by connection and profile while preserving the legacy local path', async () => {
    vi.mocked(getLatestSessionMessages).mockImplementation(async storedId => transcript(storedId, storedId) as never)

    const updateSessionState: Parameters<typeof reconcileTileTranscriptsForTest>[0]['updateSessionState'] = vi.fn(
      (_sessionId, updater) => updater({} as Parameters<typeof updater>[0])
    )

    await reconcileTileTranscriptsForTest({
      tiles: [
        {
          ownerRoute: {
            connectionId: 'connection-a',
            mode: 'remote',
            profile: 'shared-profile',
            targetProfile: 'target-a'
          },
          runtimeId: 'runtime-a',
          storedSessionId: 'stored-a'
        },
        {
          ownerRoute: { connectionId: 'connection-b', mode: 'remote', profile: 'shared-profile' },
          runtimeId: 'runtime-b',
          storedSessionId: 'stored-b'
        },
        { runtimeId: 'runtime-local', storedSessionId: 'stored-local' }
      ],
      requestSequenceRef: { current: 0 },
      signatureRef: { current: new Map<string, string>() },
      updateSessionState
    })

    // Every tile read is passive: it may serve from a warm owner backend but
    // must never cold-start one (#103375).
    expect(getLatestSessionMessages).toHaveBeenCalledWith(
      'stored-a',
      { connectionId: 'connection-a', profile: 'target-a' },
      PASSIVE_TAIL_CAPTURE_OPT
    )
    expect(getLatestSessionMessages).toHaveBeenCalledWith(
      'stored-b',
      { connectionId: 'connection-b', profile: 'shared-profile' },
      PASSIVE_TAIL_CAPTURE_OPT
    )
    expect(getLatestSessionMessages).toHaveBeenCalledWith('stored-local', undefined, PASSIVE_TAIL_CAPTURE_OPT)
    expect(updateSessionState).toHaveBeenCalledWith('runtime-a', expect.any(Function), 'stored-a')
    expect(updateSessionState).toHaveBeenCalledWith('runtime-b', expect.any(Function), 'stored-b')
    expect(updateSessionState).toHaveBeenCalledWith('runtime-local', expect.any(Function), 'stored-local')
  })

  it('skips the tile fetch when the sidebar row fingerprint is unchanged', async () => {
    $changeEventsAvailable.set(true)

    const TILE_RUNTIME_ID = 'runtime-tile-3'
    const TILE_STORED_ID = 'stored-tile-3'

    const row = makeSessionInfo({
      id: TILE_STORED_ID,
      last_active: 99,
      message_count: 2,
      preview: 'a'
    })

    setSessions([row])

    const signatureRef = { current: new Map<string, string>() }
    signatureRef.current.set(`tile-meta:${TILE_STORED_ID}`, sessionListFingerprint(row))

    vi.mocked(getLatestSessionMessages).mockResolvedValue({
      messages: [
        { content: 'q', role: 'user', timestamp: 1 },
        { content: 'a', role: 'assistant', timestamp: 2 }
      ],
      session_id: TILE_STORED_ID
    } as never)

    const updateSessionState = vi.fn()
    const requestSequenceRef = { current: 0 }

    await act(async () => {
      await reconcileTileTranscriptsForTest({
        tiles: [{ storedSessionId: TILE_STORED_ID, runtimeId: TILE_RUNTIME_ID }],
        requestSequenceRef,
        signatureRef,
        updateSessionState
      })
    })

    // The row's message_count / last_active / preview have not moved, so the
    // 120-row fetch itself is skipped — not just the paint (#95767).
    expect(getLatestSessionMessages).not.toHaveBeenCalled()
    expect(updateSessionState).not.toHaveBeenCalled()
  })

  it('still fetches when the sidebar row moved', async () => {
    $changeEventsAvailable.set(true)

    const TILE_RUNTIME_ID = 'runtime-tile-4'
    const TILE_STORED_ID = 'stored-tile-4'

    const row = makeSessionInfo({
      id: TILE_STORED_ID,
      last_active: 100,
      message_count: 3,
      preview: 'new answer'
    })

    setSessions([row])
    // Armed for the OLD row — the new row must break the gate and fetch.
    const signatureRef = { current: new Map<string, string>() }
    signatureRef.current.set(
      `tile-meta:${TILE_STORED_ID}`,
      sessionListFingerprint({ ...row, last_active: 99, message_count: 2, preview: 'a' })
    )

    vi.mocked(getLatestSessionMessages).mockResolvedValue({
      messages: [
        { content: 'q', role: 'user', timestamp: 1 },
        { content: 'a', role: 'assistant', timestamp: 2 },
        { content: 'new answer', role: 'assistant', timestamp: 3 }
      ],
      session_id: TILE_STORED_ID
    } as never)

    const updateSessionState = vi.fn()
    const requestSequenceRef = { current: 0 }

    await act(async () => {
      await reconcileTileTranscriptsForTest({
        tiles: [{ storedSessionId: TILE_STORED_ID, runtimeId: TILE_RUNTIME_ID }],
        requestSequenceRef,
        signatureRef,
        updateSessionState
      })
    })

    expect(getLatestSessionMessages).toHaveBeenCalledWith(TILE_STORED_ID, undefined, PASSIVE_TAIL_CAPTURE_OPT)
    expect(updateSessionState).toHaveBeenCalled()
  })

  it('reads an older page so a long turn filling the newest page keeps the rendered prefix', async () => {
    const row = (id: number) => ({ content: `row-${id}`, id, role: 'user' as const, timestamp: id })

    const page = (ids: number[], offset: number) => ({
      messages: ids.map(row),
      pagination: { limit: ids.length, offset, order: 'latest' as const, returned: ids.length },
      session_id: ACTIVE_STORED_ID
    })

    const fixture = makeRefresh()
    const rendered = { ...fixture.state, messages: toChatMessages([row(1), row(2)]) }
    fixture.states.set(ACTIVE_RUNTIME_ID, rendered)
    publishSessionState(ACTIVE_RUNTIME_ID, rendered)
    vi.mocked(getLatestSessionMessages).mockResolvedValue(page([4, 5], 0) as never)
    vi.mocked(getOlderSessionMessages).mockResolvedValueOnce(page([2, 3], 2) as never)

    await fixture.refresh()

    expect(getOlderSessionMessages).toHaveBeenCalledTimes(1)
    expect(getOlderSessionMessages).toHaveBeenCalledWith(ACTIVE_STORED_ID, expect.anything(), 2)
    expect(fixture.states.get(ACTIVE_RUNTIME_ID)?.messages.map(message => message.rowId)).toEqual([1, 2, 3, 4, 5])
  })

  it('refreshes a local/Desktop session when sessions.changed ticks', async () => {
    $changeEventsAvailable.set(true)
    $activeSessionId.set(ACTIVE_RUNTIME_ID)
    $selectedStoredSessionId.set(ACTIVE_STORED_ID)
    setSessionOwnerHint(ACTIVE_STORED_ID, {
      connectionId: 'stale-owner',
      mode: 'remote',
      profile: 'wrong-profile',
      targetProfile: 'wrong-target'
    })
    setSessions([
      {
        connectionId: 'future-visible-owner',
        id: ACTIVE_STORED_ID,
        profile: 'desktop-profile',
        source: 'desktop',
        targetProfile: 'must-not-rewrite-visible-row'
      } as never
    ])
    const fixture = makeRefresh(resolveActiveTranscriptSession)
    vi.mocked(getLatestSessionMessages).mockResolvedValue(transcript('external answer') as never)

    renderSync(fixture.refresh)

    act(() => notifySessionsChanged())

    await waitFor(() =>
      expect(fixture.states.get(ACTIVE_RUNTIME_ID)?.messages.at(-1)?.parts[0]).toMatchObject({
        text: 'external answer'
      })
    )
    expect(getLatestSessionMessages).toHaveBeenCalledWith(ACTIVE_STORED_ID, 'desktop-profile', TAIL_CAPTURE_OPT)
  })

  it('does not add a periodic transcript poll to local/Desktop sessions', async () => {
    vi.useFakeTimers()
    $changeEventsAvailable.set(true)
    const refresh = vi.fn(async () => undefined)

    renderSync(refresh)
    // Exactly the one connect-time pull (#94779) — no timer after it.
    expect(refresh).toHaveBeenCalledTimes(1)

    await act(async () => {
      vi.advanceTimersByTime(60_000)
      await Promise.resolve()
    })

    expect(refresh).toHaveBeenCalledTimes(1)
  })

  it('retains the existing periodic backstop for messaging sessions', async () => {
    vi.useFakeTimers()
    $changeEventsAvailable.set(true)
    const refresh = vi.fn(async () => undefined)

    renderSync(refresh, { activeIsMessaging: true })
    expect(refresh).toHaveBeenCalledTimes(1)
    await act(async () => Promise.resolve())
    refresh.mockClear()

    await act(async () => {
      vi.advanceTimersByTime(30_000)
      await Promise.resolve()
    })

    expect(refresh).toHaveBeenCalledTimes(1)
  })

  it('only defers an external tick while busy, then refreshes once after idle', async () => {
    $changeEventsAvailable.set(true)
    const refresh = vi.fn(async () => undefined)

    renderSync(refresh)
    refresh.mockClear() // drop the connect-time pull; this test is about busy transitions

    act(() => setBusy(true))
    act(() => setBusy(false))
    expect(refresh).not.toHaveBeenCalled()
    act(() => setBusy(true))

    act(() => {
      notifySessionsChanged()
      notifySessionsChanged()
    })
    expect(refresh).not.toHaveBeenCalled()

    act(() => setBusy(false))
    await waitFor(() => expect(refresh).toHaveBeenCalledTimes(1))
  })

  it('pulls the open transcript once per (re)connect, not on session switches (#94779)', () => {
    $changeEventsAvailable.set(true)
    const refresh = vi.fn(async () => undefined)

    const { rerender } = renderSync(refresh, { gatewayState: 'connecting' })
    expect(refresh).not.toHaveBeenCalled()

    rerender({ gatewayState: 'open' })
    expect(refresh).toHaveBeenCalledTimes(1)

    rerender({ activeSessionId: 'runtime-other', activeStoredSessionId: 'stored-other', gatewayState: 'open' })
    expect(refresh).toHaveBeenCalledTimes(1)

    rerender({ activeSessionId: 'runtime-other', activeStoredSessionId: 'stored-other', gatewayState: 'closed' })
    rerender({ activeSessionId: 'runtime-other', activeStoredSessionId: 'stored-other', gatewayState: 'open' })
    expect(refresh).toHaveBeenCalledTimes(2)
  })

  it('refreshes the open transcript when the window is viewed again (#125532)', () => {
    $changeEventsAvailable.set(true)
    const refresh = vi.fn(async () => undefined)

    renderSync(refresh)
    refresh.mockClear() // drop the connect-time pull; this test is about returns

    // One return fires both visibilitychange and focus — a single read.
    act(() => {
      document.dispatchEvent(new Event('visibilitychange'))
      window.dispatchEvent(new Event('focus'))
    })
    expect(refresh).toHaveBeenCalledTimes(1)
  })

  it('refreshes on the visibility leg alone when the window is visible but unfocused (#125532 review)', () => {
    // A visible-but-unfocused window (another app in front, read without
    // clicking) never receives `focus`; the visibility leg must stand on
    // `visible` alone or the return refresh is lost entirely.
    vi.spyOn(document, 'hasFocus').mockReturnValue(false)
    $changeEventsAvailable.set(true)
    const refresh = vi.fn(async () => undefined)

    renderSync(refresh)
    refresh.mockClear() // drop the connect-time pull; this test is about returns

    act(() => {
      document.dispatchEvent(new Event('visibilitychange'))
    })
    expect(refresh).toHaveBeenCalledTimes(1)
  })

  it('reconciles workspace tiles on return, not just the main pane (#125532 review)', async () => {
    // A zombie socket that survives sleep replays no sessions.changed tick, so
    // the tile reconcile driven by run() never fires; bot canonical chats never
    // resolve through the main-pane path, and the tile stays pre-sleep forever.
    const tileRuntimeId = 'runtime-wake-tile'
    const tileStoredId = 'stored-wake-tile'
    $sessionTiles.set([{ runtimeId: tileRuntimeId, storedSessionId: tileStoredId }])
    publishSessionState(tileRuntimeId, createClientSessionState(tileStoredId))
    vi.mocked(getLatestSessionMessages).mockResolvedValue(transcript('wake tile answer', tileStoredId) as never)

    const refresh = vi.fn(async () => undefined)
    renderSync(refresh)
    refresh.mockClear() // drop the connect-time pull; this test is about returns
    vi.mocked(getLatestSessionMessages).mockClear()

    await act(async () => {
      document.dispatchEvent(new Event('visibilitychange'))
    })

    expect(refresh).toHaveBeenCalledTimes(1) // main pane still covered
    await waitFor(() =>
      expect(getLatestSessionMessages).toHaveBeenCalledWith(tileStoredId, undefined, PASSIVE_TAIL_CAPTURE_OPT)
    )
  })

  it('reconciles tiles on return in a workspace with no selected session (#125532 review)', async () => {
    // A workspace whose pane shows only bot tiles has no main-pane selection
    // (activeSessionId null); the return reconcile must still reach the tiles,
    // while the main-pane refresh stays silent for lack of a session to resolve.
    const tileRuntimeId = 'runtime-tile-only'
    const tileStoredId = 'stored-tile-only'
    $sessionTiles.set([{ runtimeId: tileRuntimeId, storedSessionId: tileStoredId }])
    publishSessionState(tileRuntimeId, createClientSessionState(tileStoredId))
    vi.mocked(getLatestSessionMessages).mockResolvedValue(transcript('tile only answer', tileStoredId) as never)

    const refresh = vi.fn(async () => undefined)
    renderSync(refresh, { activeSessionId: null, activeStoredSessionId: null })

    await act(async () => {
      document.dispatchEvent(new Event('visibilitychange'))
    })

    expect(refresh).not.toHaveBeenCalled() // nothing selected in the main pane
    await waitFor(() =>
      expect(getLatestSessionMessages).toHaveBeenCalledWith(tileStoredId, undefined, PASSIVE_TAIL_CAPTURE_OPT)
    )
  })

  it('does not refresh on a visibilitychange to hidden (#125532 review)', () => {
    vi.spyOn(document, 'visibilityState', 'get').mockReturnValue('hidden')
    $changeEventsAvailable.set(true)
    const refresh = vi.fn(async () => undefined)

    renderSync(refresh)
    refresh.mockClear()

    act(() => {
      document.dispatchEvent(new Event('visibilitychange'))
    })
    expect(refresh).not.toHaveBeenCalled()
  })

  it('throttles return refreshes inside the minimum gap (#125532)', () => {
    vi.useFakeTimers()
    $changeEventsAvailable.set(true)
    const refresh = vi.fn(async () => undefined)

    renderSync(refresh)
    refresh.mockClear()

    act(() => {
      window.dispatchEvent(new Event('focus'))
    })
    expect(refresh).toHaveBeenCalledTimes(1)

    // A rapid cmd-tab pair inside the gap adds no read...
    act(() => {
      window.dispatchEvent(new Event('focus'))
    })
    expect(refresh).toHaveBeenCalledTimes(1)

    // ...but the next return after the gap catches up again.
    act(() => {
      vi.advanceTimersByTime(TRANSCRIPT_RETURN_REFRESH_MIN_GAP_MS)
      window.dispatchEvent(new Event('focus'))
    })
    expect(refresh).toHaveBeenCalledTimes(2)
  })

  it('coalesces a burst of returns into one poll, then refreshes after the floor', () => {
    vi.useFakeTimers()
    $changeEventsAvailable.set(false)
    const refreshCronJobs = vi.fn(async () => undefined)

    renderSync(vi.fn(async () => undefined), { refreshCronJobs })
    refreshCronJobs.mockClear()

    // One app switch fires both legs; five of them must not mean ten passes.
    act(() => {
      for (let i = 0; i < 5; i += 1) {
        document.dispatchEvent(new Event('visibilitychange'))
        window.dispatchEvent(new Event('focus'))
      }
    })

    expect(refreshCronJobs).toHaveBeenCalledTimes(1)

    act(() => {
      vi.advanceTimersByTime(4_000)
      document.dispatchEvent(new Event('visibilitychange'))
    })
    expect(refreshCronJobs).toHaveBeenCalledTimes(1)

    act(() => {
      vi.advanceTimersByTime(1_000)
      window.dispatchEvent(new Event('focus'))
    })
    expect(refreshCronJobs).toHaveBeenCalledTimes(2)
  })

  it('does not refresh on return while the gateway is closed (#125532)', () => {
    $changeEventsAvailable.set(true)
    const refresh = vi.fn(async () => undefined)

    renderSync(refresh, { gatewayState: 'closed' })
    refresh.mockClear()

    act(() => {
      document.dispatchEvent(new Event('visibilitychange'))
      window.dispatchEvent(new Event('focus'))
    })
    expect(refresh).not.toHaveBeenCalled()
  })

  it('coalesces a burst of global session-change ticks', async () => {
    vi.useFakeTimers()
    $changeEventsAvailable.set(true)
    const refresh = vi.fn(async () => undefined)

    renderSync(refresh)
    refresh.mockClear() // drop the connect-time pull; this test is about tick coalescing

    act(() => {
      for (let index = 0; index < 20; index += 1) {
        notifySessionsChanged()
      }
    })
    expect(refresh).toHaveBeenCalledTimes(1)

    await act(async () => {
      vi.advanceTimersByTime(9_999)
      await Promise.resolve()
    })

    expect(refresh).toHaveBeenCalledTimes(1)
  })

  it('refreshes the projects list and tree on a projects.changed tick (#53046, #56757)', async () => {
    // projects.db is written by the CLI and other windows — processes that never
    // touch the gateway's transports. Without the tick-driven refresh their
    // creates/folder edits never reach the Projects UI until a manual refresh.
    $changeEventsAvailable.set(true)

    renderSync(vi.fn(async () => undefined))

    act(() => notifyProjectsChanged())

    await waitFor(() => expect(refreshProjects).toHaveBeenCalledTimes(1))
    await waitFor(() => expect(refreshProjectTree).toHaveBeenCalled())
  })

  it('does not refresh projects on a bare sessions.changed tick', async () => {
    // The two stores are independent: a sessions.changed refresh pulls the tree
    // (grouping of the same rows) but must not also fire a projects.list read.
    $changeEventsAvailable.set(true)

    renderSync(vi.fn(async () => undefined))

    act(() => notifySessionsChanged())

    await waitFor(() => expect(refreshProjectTree).toHaveBeenCalled())
    expect(refreshProjects).not.toHaveBeenCalled()
  })
})

describe('reconcileActiveTranscript', () => {
  describe.each(['original', 'regenerated'])('Refresh with the %s answer selected (#175927)', selected => {
    const page = transcript('regenerated')
    const [question, answer] = page.messages
    const earlier = [
      { ...question, id: 1, content: 'first' },
      { ...answer, id: 2, content: 'first reply' }
    ]
    const prompt = { ...question, id: 5, timestamp: 3 }
    const reply = { ...answer, id: 6, timestamp: 4 }
    const notice: ChatMessage = { id: 'fallback', role: 'system', parts: [{ type: 'text', text: 'Switched model' }] }
    const choice = selected === 'original' ? 1 : 2

    function regenerate(prefix: ChatMessage[], parts: ChatMessage['parts'], trailing: ChatMessage[] = []) {
      const { state, states, refresh } = makeRefresh()

      state.messages = [
        ...prefix,
        ...toChatMessages([
          { ...prompt, id: 3 },
          { ...reply, id: 4, content: 'original' }
        ])
      ]

      const plan = planReload(state.messages, state.messages.at(-1)!.id)!
      const reload = applyReloadOptimistic(state, plan)
      const messages = rebindSurvivorRowIds(reload.messages, prefix.length ? [1] : [])

      messages.push({
        id: 'assistant-stream-1',
        role: 'assistant',
        branchGroupId: plan.branchGroupId,
        parts,
        pending: false
      })

      const { result, rerender } = renderHook(useRuntimeMessageRepository, { initialProps: messages })
      const visible = result.current.messages.filter((_, i) => i <= prefix.length || i === prefix.length + choice)
      const current = applyBranchVisibility(
        { ...state, messages },
        visible.map(item => item.message)
      )

      states.set(ACTIVE_RUNTIME_ID, { ...current, messages: [...current.messages, ...trailing] })

      return async (rows: typeof page.messages) => {
        vi.mocked(getLatestSessionMessages).mockResolvedValueOnce({ ...page, messages: rows })
        await refresh()

        const synced = states.get(ACTIVE_RUNTIME_ID)!.messages
        const turn = synced.filter(row => row.role !== 'system').slice(prefix.length ? earlier.length : 0)

        expect(turn[0].rowId).toBe(prompt.id)
        expect(turn.slice(1).map(chatMessageText)).toEqual(['original', chatMessageText(messages.at(-1)!)])
        rerender(synced)

        const { headId, messages: items } = result.current
        const siblings = items.filter(item => item.message.id === turn[1].id || item.message.id === turn[2].id)

        expect(siblings).toHaveLength(2)
        expect(siblings[0].parentId).toBe(siblings[1].parentId)
        expect(trailing.length ? items.at(-1)!.parentId : headId).toBe(turn[choice].id)
        expect(synced.filter(row => row.role === 'system')).toEqual([
          ...prefix.filter(row => row.role === 'system'),
          ...trailing
        ])

        return turn[2]
      }
    }

    it.each(['none', 'after'])('keeps both answers across a prompt-only read (notice: %s)', async where => {
      const sync = regenerate([], [{ type: 'text', text: 'regenerated' }], where === 'after' ? [notice] : [])

      await sync([prompt])
      expect((await sync([prompt, reply])).rowId).toBe(reply.id)
    })

    it('matches the prompt across a local notice between turns', async () => {
      const sync = regenerate([...toChatMessages(earlier), notice], [{ type: 'text', text: 'regenerated' }])

      expect((await sync([...earlier, prompt, reply])).rowId).toBe(reply.id)
    })

    it.each(['', 'Let me check.'])('keeps both answers when storage ends at a tool call after "%s"', async content => {
      const call = { id: 'call-1', type: 'function', function: { name: 'terminal', arguments: '{}' } }
      const partial = [
        ...earlier,
        prompt,
        { ...reply, content, tool_calls: [call] },
        { id: 7, role: 'tool' as const, content: 'done', tool_call_id: call.id, timestamp: 5 }
      ]
      const complete = [...partial, { ...reply, id: 8, timestamp: 6 }]
      const parts: ChatMessage['parts'] = []

      if (content) {
        parts.push(
          { type: 'text', text: content },
          { type: 'tool-call', toolCallId: call.id, toolName: 'terminal', result: 'done' }
        )
      }

      parts.push({ type: 'text', text: 'regenerated' })
      const sync = regenerate(toChatMessages(earlier), parts)

      for (const rows of [partial, complete]) {
        const synced = await sync(rows)

        expect(synced.id).toBe(rows === partial ? 'assistant-stream-1' : toChatMessages(complete).at(-1)!.id)
        expect(synced.parts.map(part => (part.type === 'text' ? part.text : part.type))).toEqual(
          content ? [content, 'tool-call', 'regenerated'] : ['tool-call', 'regenerated']
        )
        expect(synced.parts).toContainEqual(expect.objectContaining({ type: 'tool-call', toolCallId: call.id }))
      }
    })
  })

  it.each(['B0', 'B1'])('browsing one refreshed turn leaves a later one on %s (#175927)', async later => {
    const { state } = makeRefresh()

    const stored = (start: number, ...texts: string[]) =>
      toChatMessages(
        texts.map((content, i) => ({ id: start + i, timestamp: i + 1, role: i % 2 ? 'assistant' : 'user', content }))
      )

    const { result, rerender } = renderHook(
      ({ messages }) =>
        useIncrementalExternalStoreRuntime({
          messageRepository: useRuntimeMessageRepository(messages),
          isRunning: false,
          onNew: async () => undefined,
          setMessages: next => {
            state.messages = applyBranchVisibility({ ...state, messages }, next).messages
          }
        }),
      { initialProps: { messages: stored(1, 'Q1', 'A0') } }
    )

    const show = (messages: ChatMessage[]) => {
      state.messages = messages
      rerender({ messages })
    }

    const refreshAnswer = (page: ChatMessage[], rebound: [number, null | number][]) => {
      const plan = planReload(state.messages, state.messages.at(-1)!.id)!
      const reloaded = rebindSurvivorRowIds(applyReloadOptimistic(state, plan).messages, new Map(rebound))
      const prompt = { ...reloaded[plan.userIndex], rowId: page.at(-2)!.rowId }

      show([
        ...reloaded.with(plan.userIndex, prompt),
        { ...page.at(-1)!, id: `assistant-stream-${page.length}`, branchGroupId: plan.branchGroupId }
      ])
      show(graftRefreshedTailOntoBackfill(page, state.messages))
    }

    const pick = (index: number, position: 'next' | 'previous') => {
      act(() => result.current.thread.getMessageByIndex(index).switchToBranch({ position }))
      show(state.messages)
    }

    const answers = () =>
      [1, 3].map(index => {
        if (index >= result.current.thread.getState().messages.length) {
          return 'no answer shown'
        }

        const { branchCount, branchNumber, content } = result.current.thread.getMessageByIndex(index).getState()!

        return [content.map(part => (part.type === 'text' ? part.text : '')).join(''), branchNumber, branchCount]
      })

    show(stored(1, 'Q1', 'A0'))
    refreshAnswer(stored(3, 'Q1', 'A1'), [
      [1, null],
      [2, null]
    ])
    show(graftRefreshedTailOntoBackfill(stored(3, 'Q1', 'A1', 'Q2', 'B0'), state.messages))
    refreshAnswer(stored(7, 'Q1', 'A1', 'Q2', 'B1'), [
      [3, 7],
      [4, 8],
      [5, null],
      [6, null]
    ])

    if (later === 'B0') {
      pick(3, 'previous')
    }

    const second = [later, later === 'B0' ? 1 : 2, 2]

    expect(answers()).toEqual([['A1', 2, 2], second])
    pick(1, 'previous')
    expect(answers()).toEqual([['A0', 1, 2], second])
    pick(1, 'next')
    expect(answers()).toEqual([['A1', 2, 2], second])
    // The later turn's own arrows still leave the earlier turn alone.
    pick(1, 'previous')
    pick(3, later === 'B0' ? 'next' : 'previous')
    expect(answers()).toEqual([['A0', 1, 2], later === 'B0' ? ['B1', 2, 2] : ['B0', 1, 2]])
  })

  it('keeps both forks when a later reload rebinds earlier rows (#175927)', async () => {
    const { state, states, refresh } = makeRefresh()
    const page = transcript('first new')
    const rows = [
      { ...page.messages[0], id: 11 },
      { ...page.messages[1], id: 12 },
      { ...page.messages[0], id: 13, content: 'next', timestamp: 3 },
      { ...page.messages[1], id: 14, content: 'second new', timestamp: 4 }
    ]
    const [first, old, second, other] = toChatMessages(rows.map((row, i) => ({ ...row, id: i + 1 })))
    state.messages = [
      first,
      { ...old, id: 'original', rowId: undefined, parts: [{ type: 'text', text: 'first old' }], branchGroupId: 'a' },
      {
        ...old,
        id: 'assistant-stream-first',
        branchGroupId: 'a',
        hidden: true,
        persistedTurn: { complete: true, final_assistant_row_id: 2, row_ids: [1, 2] },
        durableComplete: true
      },
      second,
      { ...other, parts: [{ type: 'text', text: 'second old' }] }
    ]
    const plan = planReload(state.messages, other.id)!
    const reload = applyReloadOptimistic(state, plan)
    const survivors = new Map([
      [1, 11],
      [2, 12],
      [3, null],
      [4, null]
    ])
    state.messages = rebindSurvivorRowIds(reload.messages, survivors)
    state.messages.push({ ...other, id: 'assistant-stream-second', rowId: 14, branchGroupId: plan.branchGroupId })
    vi.mocked(getLatestSessionMessages).mockResolvedValueOnce({ ...page, messages: rows })
    await refresh()

    const synced = states.get(ACTIVE_RUNTIME_ID)!.messages
    expect(synced.map(chatMessageText)).toEqual([
      'question',
      'first old',
      'first new',
      'next',
      'second old',
      'second new'
    ])
    const { result } = renderHook(() => useRuntimeMessageRepository(synced))
    expect(result.current.messages.map(item => item.parentId)).toEqual([
      null,
      synced[0].id,
      synced[0].id,
      'original',
      synced[3].id,
      synced[3].id
    ])
  })

  it('keeps an un-acked optimistic user row when the refresh lands mid-send', async () => {
    const fixture = makeRefresh()
    const optimisticId = 'user-1758100000000-ab12cd'

    fixture.state.messages = [
      { id: optimisticId, parts: [{ text: 'the message I just sent', type: 'text' }], role: 'user' }
    ]
    vi.mocked(getLatestSessionMessages).mockResolvedValue(transcript('an older answer') as never)

    await fixture.refresh()

    const messages = fixture.states.get(ACTIVE_RUNTIME_ID)?.messages ?? []

    expect(messages.map(message => message.id)).toContain(optimisticId)
  })

  it('skips a freshly minted, still-empty draft instead of 404ing on its unpersisted row (#123622)', async () => {
    // A dedicated id, never reused by another test, so marking it "created this
    // run" cannot leak into an unrelated case sharing ACTIVE_STORED_ID.
    const draftStoredId = 'stored-draft-123622'
    const fixture = makeRefresh()

    fixture.selectedStoredSessionIdRef.current = draftStoredId
    markSessionCreatedThisRun(draftStoredId)

    await fixture.refresh()

    expect(getLatestSessionMessages).not.toHaveBeenCalled()
  })

  it('keeps one failed assistant bubble when refresh rebuilds the same tail turn under a new id', async () => {
    const fixture = makeRefresh()
    fixture.state.messages = [
      {
        id: 'optimistic-user',
        parts: [{ text: 'question', type: 'text' }],
        role: 'user'
      },
      {
        error: 'connection lost after completion',
        errorSurface: { code: 'transport_lost', layer: 'streaming', retryable: true },
        id: 'assistant-live-before-refresh',
        parts: [{ text: 'answer', type: 'text' }],
        role: 'assistant'
      }
    ]
    vi.mocked(getLatestSessionMessages).mockResolvedValue(transcript('answer') as never)

    await fixture.refresh()

    const messages = fixture.states.get(ACTIVE_RUNTIME_ID)?.messages ?? []
    const assistants = messages.filter(message => message.role === 'assistant')

    expect(assistants).toHaveLength(1)
    expect(assistants[0]).toMatchObject({
      error: 'connection lost after completion',
      errorSurface: { code: 'transport_lost', layer: 'streaming', retryable: true },
      pending: false
    })
  })

  it('resolves and hydrates a messaging session from the messaging sessions store', async () => {
    setSessionOwnerHint(ACTIVE_STORED_ID, {
      connectionId: 'stale-messaging-owner',
      mode: 'remote',
      profile: 'wrong-profile',
      targetProfile: 'wrong-target'
    })
    setMessagingSessions([{ id: ACTIVE_STORED_ID, profile: 'messaging-profile', source: 'telegram' } as never])
    const fixture = makeRefresh(resolveActiveTranscriptSession)
    vi.mocked(getLatestSessionMessages).mockResolvedValue(transcript('telegram answer') as never)

    await fixture.refresh()

    expect(getLatestSessionMessages).toHaveBeenCalledWith(ACTIVE_STORED_ID, 'messaging-profile', TAIL_CAPTURE_OPT)
    expect(fixture.states.get(ACTIVE_RUNTIME_ID)?.messages.at(-1)?.parts[0]).toMatchObject({
      text: 'telegram answer'
    })
  })

  it('resolves and hydrates a cron session from the cron sessions store', async () => {
    setCronSessions([{ id: ACTIVE_STORED_ID, profile: 'cron-profile', source: 'cron' } as never])
    const fixture = makeRefresh(resolveActiveTranscriptSession)
    vi.mocked(getLatestSessionMessages).mockResolvedValue(transcript('cron progress') as never)

    await fixture.refresh()

    expect(getLatestSessionMessages).toHaveBeenCalledWith(ACTIVE_STORED_ID, 'cron-profile', TAIL_CAPTURE_OPT)
    expect(fixture.states.get(ACTIVE_RUNTIME_ID)?.messages.at(-1)?.parts[0]).toMatchObject({
      text: 'cron progress'
    })
  })

  it('fails closed when a hidden session id has multiple owner hints', async () => {
    const ambiguousStoredSessionId = 'ambiguous-hidden-chat'
    setSessionOwnerHint(ambiguousStoredSessionId, {
      connectionId: 'owner-a',
      mode: 'remote',
      profile: 'bot'
    })
    setSessionOwnerHint(ambiguousStoredSessionId, {
      connectionId: 'owner-b',
      mode: 'remote',
      profile: 'bot'
    })
    const fixture = makeRefresh(resolveActiveTranscriptSession)
    fixture.selectedStoredSessionIdRef.current = ambiguousStoredSessionId

    await fixture.refresh()

    expect(getLatestSessionMessages).not.toHaveBeenCalled()
    expect(fixture.updateSessionState).not.toHaveBeenCalled()
  })

  it('keeps the active named-profile owner when a visible default duplicate shares the stored id', async () => {
    const S = ACTIVE_STORED_ID
    const namedOwner = { connectionId: 'remote', mode: 'remote' as const, profile: 'omar' }

    $activeSessionId.set(ACTIVE_RUNTIME_ID)
    $selectedStoredSessionId.set(S)
    setSessionOwnerHint(S, namedOwner)
    // Bot Chat lives in a workspace tile (often hidden from $sessions) while a
    // root-DB duplicate of the same stored id remains visible as `default`.
    $sessionTiles.set([
      {
        storedSessionId: S,
        runtimeId: ACTIVE_RUNTIME_ID,
        ownerRoute: namedOwner
      }
    ])
    // SAFETY: Ownership resolution reads only identity and profile fields; omitted session metadata is unused.
    setSessions([{ id: S, profile: 'default', source: 'desktop', connection_id: 'local' } as never])
    const fixture = makeRefresh(resolveActiveTranscriptSession)
    vi.mocked(getLatestSessionMessages).mockResolvedValue(transcript('named-profile answer'))

    await fixture.refresh()

    expect(getLatestSessionMessages).toHaveBeenCalledWith(S, expect.objectContaining({ profile: 'omar' }), TAIL_CAPTURE_OPT)
    expect(getLatestSessionMessages).not.toHaveBeenCalledWith(S, 'default', expect.anything())
    expect(getLatestSessionMessages).not.toHaveBeenCalledWith(
      S,
      expect.objectContaining({ profile: 'default' }),
      expect.anything()
    )
  })

  it('reads and publishes only the active hidden owner when another owner coexists', async () => {
    const ownerAStoredSessionId = 'owner-a-chat'
    const ownerBStoredSessionId = 'owner-b-hidden-chat'

    const ownerBRoute = {
      connectionId: 'owner-b',
      mode: 'remote' as const,
      profile: 'bot-route',
      targetProfile: 'bot-b'
    }

    setSessions([{ id: ownerAStoredSessionId, profile: 'bot-a', source: 'desktop' } as never])
    setSessionOwnerHint(ownerAStoredSessionId, {
      connectionId: 'owner-a',
      mode: 'remote',
      profile: 'bot-route',
      targetProfile: 'bot-a'
    })
    setSessionOwnerHint(ownerBStoredSessionId, ownerBRoute)
    const fixture = makeRefresh(resolveActiveTranscriptSession)
    fixture.selectedStoredSessionIdRef.current = ownerBStoredSessionId
    vi.mocked(getLatestSessionMessages).mockResolvedValue(transcript('owner B answer', ownerBStoredSessionId) as never)

    await fixture.refresh()

    expect(getLatestSessionMessages).toHaveBeenCalledTimes(1)
    expect(getLatestSessionMessages).toHaveBeenCalledWith(
      ownerBStoredSessionId,
      {
        connectionId: ownerBRoute.connectionId,
        profile: ownerBRoute.targetProfile
      },
      TAIL_CAPTURE_OPT
    )
    expect(fixture.updateSessionState).toHaveBeenCalledWith(
      ACTIVE_RUNTIME_ID,
      expect.any(Function),
      ownerBStoredSessionId
    )
    expect(fixture.states.get(ACTIVE_RUNTIME_ID)?.messages.at(-1)?.parts[0]).toMatchObject({
      text: 'owner B answer'
    })
  })

  it('publishes changed authoritative messages once without duplicates', async () => {
    const fixture = makeRefresh()
    vi.mocked(getLatestSessionMessages).mockResolvedValue(transcript('new answer') as never)

    await fixture.refresh()

    expect(fixture.updateSessionState).toHaveBeenCalledTimes(1)
    const messages = fixture.states.get(ACTIVE_RUNTIME_ID)?.messages ?? []
    expect(messages.map(message => message.role)).toEqual(['user', 'assistant'])
    expect(new Set(messages.map(message => message.id)).size).toBe(messages.length)

    await fixture.refresh()

    expect(fixture.updateSessionState).toHaveBeenCalledTimes(1)
  })

  it('preserves a local assistant error while hydrating authoritative messages', async () => {
    const fixture = makeRefresh()
    fixture.state.messages = [
      { id: '1-0-user', parts: [{ text: 'question', type: 'text' }], role: 'user' },
      { error: 'local failure', id: 'assistant-error', parts: [], role: 'assistant' }
    ]
    vi.mocked(getLatestSessionMessages).mockResolvedValue({
      messages: [{ content: 'question', role: 'user', timestamp: 1 }],
      session_id: ACTIVE_STORED_ID
    } as never)

    await fixture.refresh()

    const messages = fixture.states.get(ACTIVE_RUNTIME_ID)?.messages ?? []
    expect(messages.map(message => message.id)).toEqual(['1-0-user', 'assistant-error'])
    expect(messages.at(-1)?.error).toBe('local failure')
  })

  it('does not clobber a busy stream', async () => {
    const fixture = makeRefresh()
    fixture.busyRef.current = true

    await fixture.refresh()

    expect(getLatestSessionMessages).not.toHaveBeenCalled()
    expect(fixture.updateSessionState).not.toHaveBeenCalled()
  })

  it('discards a response when the active session changes in flight', async () => {
    const fixture = makeRefresh()
    let resolve: ((value: unknown) => void) | undefined
    vi.mocked(getLatestSessionMessages).mockReturnValueOnce(
      new Promise(currentResolve => {
        resolve = currentResolve
      }) as never
    )

    const request = fixture.refresh()
    fixture.selectedStoredSessionIdRef.current = 'stored-other'
    fixture.activeSessionIdRef.current = 'runtime-other'
    resolve?.(transcript('stale answer'))
    await request

    expect(fixture.updateSessionState).not.toHaveBeenCalled()
  })
})

describe('rehydrateLiveSessionStatuses', () => {
  it('restores running sessions after reconnect without opening them', () => {
    const now = 1_800_000_000_000

    rehydrateLiveSessionStatuses(
      {
        sessions: [
          {
            id: 'runtime-overnight',
            last_active: (now - SESSION_WATCHDOG_TIMEOUT_MS - 1_000) / 1000,
            session_key: 'overnight-exam-learning',
            status: 'working'
          },
          {
            id: 'runtime-cleanup',
            last_active: now / 1000,
            session_key: 'temporary-file-cleanup',
            status: 'working'
          }
        ]
      },
      now
    )

    expect($workingSessionIds.get()).toEqual(['overnight-exam-learning', 'temporary-file-cleanup'])
    expect($stalledSessionIds.get()).toEqual(['overnight-exam-learning'])
    expect($attentionSessionIds.get()).toEqual([])
  })

  it('restores a waiting turn as working and needing attention', () => {
    rehydrateLiveSessionStatuses({
      sessions: [{ id: 'runtime-needs-user', session_key: 'needs-user', status: 'waiting' }]
    })

    expect($workingSessionIds.get()).toEqual(['needs-user'])
    expect($attentionSessionIds.get()).toEqual(['needs-user'])
    expect($stalledSessionIds.get()).toEqual([])
  })

  it('ignores idle, starting, and malformed live-session rows', () => {
    rehydrateLiveSessionStatuses({
      sessions: [
        { id: 'runtime-idle', session_key: 'idle-session', status: 'idle' },
        { id: 'runtime-starting', session_key: 'starting-session', status: 'starting' },
        { id: 'runtime-malformed', status: 'working' }
      ]
    })

    expect($workingSessionIds.get()).toEqual([])
    expect($attentionSessionIds.get()).toEqual([])
    expect($stalledSessionIds.get()).toEqual([])
  })

  // #173708: the snapshot lists every session the gateway holds (thousands of idle cron rows on a
  // big state.db). Publishing a state per idle row re-spread the whole map and re-ran every status
  // computed per row, quadratic work that froze the renderer for good a few seconds after launch.
  it('publishes no session state for idle rows this window holds nothing for', () => {
    const before = $sessionStates.get()

    rehydrateLiveSessionStatuses({
      sessions: Array.from({ length: 2000 }, (_, i) => ({
        id: `runtime-cron-${i}`,
        session_key: `cron-${i}`,
        status: 'idle' as const
      }))
    })

    expect($sessionStates.get()).toBe(before)
  })

  // The snapshot still owns transitions for rows this window already holds state for.
  it.each([
    ['a busy row that went idle stops working', { busy: true }, 'stored-held', { busy: false, needsInput: false }],
    ['a waiting row that went idle clears attention', { busy: true, needsInput: true }, 'stored-held', { busy: false, needsInput: false }],
    ['a just-submitted turn stays busy before its first token', { awaitingResponse: true, busy: true }, 'stored-held', { busy: true }],
    ['a moved row publishes its new stored id', {}, 'stored-moved', { storedSessionId: 'stored-moved' }]
  ])('%s', (_name, held, storedSessionId, expected) => {
    publishSessionState('runtime-held', { ...createClientSessionState('stored-held'), ...held })

    rehydrateLiveSessionStatuses({ sessions: [{ id: 'runtime-held', session_key: storedSessionId, status: 'idle' }] })

    expect($sessionStates.get()['runtime-held']).toMatchObject(expected)
  })
})

describe('typing-aware sessions.changed deferral', () => {
  // Dedicated harness: the sessions-list spy must be the exact fn handed to
  // the hook (the shared harness above wires inner vi.fn()s and its outer spy
  // observes the transcript path instead), and EVERY param must keep a stable
  // identity across the tick-driven re-renders — an unstable prop would
  // re-run the connect-reseed effect and re-subscribe the throttle each
  // render, polluting the counts under observation.
  function renderTypingSync(refreshSessions: () => Promise<void>) {
    const stable = {
      refreshActiveTranscript: async () => undefined,
      refreshCronJobs: vi.fn(),
      refreshCurrentModel: vi.fn(),
      refreshHermesConfig: vi.fn(),
      refreshMessagingSessions: vi.fn(),
      requestGateway: vi.fn(async () => ({ sessions: [] })) as never,
      // Required by the hook's params. This harness never drives the
      // transcript path, so the updater just runs against a throwaway state —
      // but it must live in `stable` like every other prop, since a fresh
      // identity per render would re-run the connect-reseed effect.
      updateSessionState: vi.fn(
        (
          _sessionId: string,
          updater: (state: ReturnType<typeof createClientSessionState>) => ReturnType<typeof createClientSessionState>
        ) => updater(createClientSessionState(ACTIVE_STORED_ID))
      )
    }

    return renderHook(() => {
      useBackgroundSync({
        activeConnectionId: 'local',
        activeGatewayProfile: 'default',
        activeIsMessaging: false,
        activeSessionId: null,
        activeStoredSessionId: null,
        freshDraftReady: false,
        gatewayState: 'open',
        ...stable,
        refreshSessions
      })
    })
  }

  const typeKey = (): void => {
    window.dispatchEvent(new window.KeyboardEvent('keydown', { key: 'a' }))
  }

  /** Mount, land one full throttle cycle so lastRunAt sits at a known clock
   *  position, then clear the spy. */
  async function primeThrottle(refreshSessions: ReturnType<typeof vi.fn>): Promise<void> {
    act(() => notifySessionsChanged())
    await act(async () => {
      // One SESSIONS_LIST_TICK_GAP_MS covers both the immediate first tick
      // and any trailing timer the burst armed.
      vi.advanceTimersByTime(10_000)
      await Promise.resolve()
    })
    refreshSessions.mockClear()
  }

  it('holds the sessions.changed refresh through a typing burst longer than the throttle gap and lands once after the keyboard quiets', async () => {
    vi.useFakeTimers()
    $changeEventsAvailable.set(true)
    const refreshSessions = vi.fn(async () => undefined)

    renderTypingSync(refreshSessions)
    await primeThrottle(refreshSessions)

    // Keys every 200ms for ~22s — longer than SESSIONS_LIST_TICK_GAP_MS.
    // Broadcasts keep flowing; the heavy pass must not land under them.
    for (let index = 0; index < 110; index += 1) {
      typeKey()

      if (index % 10 === 0) {
        act(() => notifySessionsChanged())
      }

      await act(async () => {
        vi.advanceTimersByTime(200)
        await Promise.resolve()
      })
    }

    expect(refreshSessions).not.toHaveBeenCalled()

    await act(async () => {
      vi.advanceTimersByTime(2_000)
      await Promise.resolve()
    })

    expect(refreshSessions).toHaveBeenCalledTimes(1)

    await act(async () => {
      vi.advanceTimersByTime(10_000)
      await Promise.resolve()
    })

    expect(refreshSessions).toHaveBeenCalledTimes(1)
  })

  it('does not defer anything when the keyboard has been idle', async () => {
    vi.useFakeTimers()
    $changeEventsAvailable.set(true)
    const refreshSessions = vi.fn(async () => undefined)

    renderTypingSync(refreshSessions)
    await primeThrottle(refreshSessions)

    act(() => notifySessionsChanged())

    await act(async () => {
      vi.advanceTimersByTime(11_000)
      await Promise.resolve()
    })

    expect(refreshSessions).toHaveBeenCalledTimes(1)
  })

  it('holds sessions.changed refresh for the full IME composition, then lands once after keyboard quiet', async () => {
    vi.useFakeTimers()
    $changeEventsAvailable.set(true)
    const refreshSessions = vi.fn(async () => undefined)

    renderTypingSync(refreshSessions)
    await primeThrottle(refreshSessions)

    act(() => {
      window.dispatchEvent(new window.CompositionEvent('compositionstart', { bubbles: true, data: 'ก' }))
      notifySessionsChanged()
    })

    await act(async () => {
      vi.advanceTimersByTime(30_000)
      await Promise.resolve()
    })

    expect(refreshSessions).not.toHaveBeenCalled()

    act(() => {
      window.dispatchEvent(new window.CompositionEvent('compositionend', { bubbles: true, data: 'กำ' }))
    })

    await act(async () => {
      vi.advanceTimersByTime(1_499)
      await Promise.resolve()
    })

    expect(refreshSessions).not.toHaveBeenCalled()

    await act(async () => {
      vi.advanceTimersByTime(1)
      await Promise.resolve()
    })

    expect(refreshSessions).toHaveBeenCalledTimes(1)
  })

  it('treats insertFromComposition as a commit even when isComposing remains true', async () => {
    vi.useFakeTimers()
    $changeEventsAvailable.set(true)
    const refreshSessions = vi.fn(async () => undefined)

    renderTypingSync(refreshSessions)
    await primeThrottle(refreshSessions)

    act(() => {
      window.dispatchEvent(new window.CompositionEvent('compositionstart', { bubbles: true, data: 'ก' }))
      notifySessionsChanged()
      window.dispatchEvent(
        new window.InputEvent('input', {
          bubbles: true,
          data: 'กำ',
          inputType: 'insertFromComposition',
          isComposing: true
        })
      )
    })

    await act(async () => {
      vi.advanceTimersByTime(1_499)
      await Promise.resolve()
    })

    expect(refreshSessions).not.toHaveBeenCalled()

    await act(async () => {
      vi.advanceTimersByTime(1)
      await Promise.resolve()
    })

    expect(refreshSessions).toHaveBeenCalledTimes(1)
  })

  it.each([
    {
      activity: () =>
        window.dispatchEvent(new window.KeyboardEvent('keydown', { bubbles: true, isComposing: false, key: 'a' })),
      source: 'keyboard'
    },
    {
      activity: () =>
        window.dispatchEvent(
          new window.InputEvent('input', {
            bubbles: true,
            data: 'a',
            inputType: 'insertText',
            isComposing: false
          })
        ),
      source: 'input'
    }
  ])('recovers from a missed compositionend after trustworthy non-composing $source activity', async ({ activity }) => {
    vi.useFakeTimers()
    $changeEventsAvailable.set(true)
    const refreshSessions = vi.fn(async () => undefined)

    renderTypingSync(refreshSessions)
    await primeThrottle(refreshSessions)

    act(() => {
      window.dispatchEvent(new window.CompositionEvent('compositionstart', { bubbles: true, data: 'ก' }))
      notifySessionsChanged()
      activity()
    })

    await act(async () => {
      vi.advanceTimersByTime(1_499)
      await Promise.resolve()
    })

    expect(refreshSessions).not.toHaveBeenCalled()

    await act(async () => {
      vi.advanceTimersByTime(1)
      await Promise.resolve()
    })

    expect(refreshSessions).toHaveBeenCalledTimes(1)
  })

  it('treats beforeinput text insertion as typing even when an IME emits no keydown', async () => {
    vi.useFakeTimers()
    $changeEventsAvailable.set(true)
    const refreshSessions = vi.fn(async () => undefined)

    renderTypingSync(refreshSessions)
    await primeThrottle(refreshSessions)

    act(() => {
      window.dispatchEvent(
        new window.InputEvent('beforeinput', { bubbles: true, data: 'ก', inputType: 'insertText' })
      )
      notifySessionsChanged()
    })

    await act(async () => {
      vi.advanceTimersByTime(1_499)
      await Promise.resolve()
    })

    expect(refreshSessions).not.toHaveBeenCalled()

    await act(async () => {
      vi.advanceTimersByTime(1)
      await Promise.resolve()
    })

    expect(refreshSessions).toHaveBeenCalledTimes(1)
  })

  it('does not leak composition warmth when one of two sync mounts unmounts mid-composition', async () => {
    vi.useFakeTimers()
    $changeEventsAvailable.set(true)
    const refreshSessions = vi.fn(async () => undefined)

    const first = renderTypingSync(refreshSessions)
    renderTypingSync(refreshSessions)
    await primeThrottle(refreshSessions)

    act(() => {
      window.dispatchEvent(new window.CompositionEvent('compositionstart', { bubbles: true, data: 'ก' }))
      first.unmount()
      window.dispatchEvent(new window.CompositionEvent('compositionend', { bubbles: true, data: 'กำ' }))
      notifySessionsChanged()
    })

    await act(async () => {
      vi.advanceTimersByTime(1_499)
      await Promise.resolve()
    })

    expect(refreshSessions).not.toHaveBeenCalled()

    await act(async () => {
      vi.advanceTimersByTime(1)
      await Promise.resolve()
    })

    expect(refreshSessions).toHaveBeenCalledTimes(1)
  })

  it.each([
    {
      activity: () =>
        window.dispatchEvent(new window.KeyboardEvent('keydown', { bubbles: true, isComposing: true, key: 'Process' })),
      metadata: 'KeyboardEvent.isComposing'
    },
    {
      activity: () => {
        const event = new window.KeyboardEvent('keydown', { bubbles: true, isComposing: false, key: 'Process' })
        Object.defineProperties(event, {
          keyCode: { value: 229 },
          which: { value: 229 }
        })
        window.dispatchEvent(event)
      },
      metadata: 'legacy keyCode/which 229'
    },
    {
      activity: () =>
        window.dispatchEvent(
          new window.InputEvent('input', {
            bubbles: true,
            data: 'ก',
            inputType: 'insertText',
            isComposing: true
          })
        ),
      metadata: 'InputEvent.isComposing'
    },
    {
      activity: () =>
        window.dispatchEvent(
          new window.InputEvent('beforeinput', {
            bubbles: true,
            data: 'ก',
            inputType: 'insertCompositionText',
            isComposing: false
          })
        ),
      metadata: 'composition inputType'
    }
  ])('holds refresh while $metadata reports active IME composition', async ({ activity }) => {
    vi.useFakeTimers()
    $changeEventsAvailable.set(true)
    const refreshSessions = vi.fn(async () => undefined)

    renderTypingSync(refreshSessions)
    await primeThrottle(refreshSessions)

    act(() => {
      activity()
      notifySessionsChanged()
    })

    await act(async () => {
      vi.advanceTimersByTime(30_000)
      await Promise.resolve()
    })

    expect(refreshSessions).not.toHaveBeenCalled()
  })

  it('keeps composition active when focus moves between elements inside the renderer', async () => {
    vi.useFakeTimers()
    $changeEventsAvailable.set(true)
    const refreshSessions = vi.fn(async () => undefined)
    const input = document.createElement('input')
    document.body.append(input)

    renderTypingSync(refreshSessions)
    await primeThrottle(refreshSessions)

    act(() => {
      input.dispatchEvent(new window.CompositionEvent('compositionstart', { bubbles: true, data: 'ก' }))
      notifySessionsChanged()
      input.dispatchEvent(new window.FocusEvent('blur', { bubbles: false }))
    })

    await act(async () => {
      vi.advanceTimersByTime(30_000)
      await Promise.resolve()
    })

    expect(refreshSessions).not.toHaveBeenCalled()

    act(() => {
      input.dispatchEvent(new window.CompositionEvent('compositionend', { bubbles: true, data: 'กำ' }))
      input.remove()
    })
  })

  it('releases an abandoned composition state on window blur and lands at the next quiet check', async () => {
    vi.useFakeTimers()
    $changeEventsAvailable.set(true)
    const refreshSessions = vi.fn(async () => undefined)

    renderTypingSync(refreshSessions)
    await primeThrottle(refreshSessions)

    act(() => {
      window.dispatchEvent(new window.CompositionEvent('compositionstart', { bubbles: true, data: 'ก' }))
      notifySessionsChanged()
      window.dispatchEvent(new window.Event('blur'))
    })

    // The renderer is no longer typing as soon as the whole window blurs. The
    // already-scheduled trailing refresh remains bounded by one quiet interval.
    expect(isTypingBurstActive()).toBe(false)

    await act(async () => {
      vi.advanceTimersByTime(1_500)
      await Promise.resolve()
    })

    expect(refreshSessions).toHaveBeenCalledTimes(1)
  })

  it('does not create phantom typing warmth when an idle renderer blurs', async () => {
    vi.useFakeTimers()
    $changeEventsAvailable.set(true)
    const refreshSessions = vi.fn(async () => undefined)

    renderTypingSync(refreshSessions)
    await primeThrottle(refreshSessions)

    act(() => {
      window.dispatchEvent(new window.Event('blur'))
      notifySessionsChanged()
    })

    await act(async () => {
      vi.advanceTimersByTime(0)
      await Promise.resolve()
    })

    expect(refreshSessions).toHaveBeenCalledTimes(1)
  })

  it('does not carry abandoned composition warmth across a full sync teardown', async () => {
    vi.useFakeTimers()
    $changeEventsAvailable.set(true)
    const refreshSessions = vi.fn(async () => undefined)

    const first = renderTypingSync(refreshSessions)
    await primeThrottle(refreshSessions)

    act(() => {
      window.dispatchEvent(new window.CompositionEvent('compositionstart', { bubbles: true, data: 'ก' }))
      first.unmount()
    })

    renderTypingSync(refreshSessions)
    refreshSessions.mockClear()
    act(() => notifySessionsChanged())

    await act(async () => {
      vi.advanceTimersByTime(1_500)
      await Promise.resolve()
    })

    expect(refreshSessions).toHaveBeenCalled()
  })
})

describe('an empty persisted page over a populated runtime', () => {
  // A backend respawn (or a state.db read racing the change event) answers a
  // refresh with zero rows. That page is not proof the transcript is empty;
  // accepting it blanks the view, flips the routed thread into its loading
  // branch and re-runs the composer lifecycle.
  const populated = (): ChatMessage[] => [
    { id: 'user-1', parts: [{ text: 'question', type: 'text' }], role: 'user' },
    { id: 'assistant-1', parts: [{ text: 'answer', type: 'text' }], role: 'assistant' }
  ]

  const emptyPage = (sessionId = ACTIVE_STORED_ID) => ({ messages: [], session_id: sessionId })

  it('active pane: keeps the transcript and records no signature for the ignored page', async () => {
    const fixture = makeRefresh()

    fixture.state.messages = populated()
    publishSessionState(ACTIVE_RUNTIME_ID, fixture.state)
    vi.mocked(getLatestSessionMessages).mockResolvedValue(emptyPage() as never)

    await fixture.refresh()

    expect(fixture.updateSessionState).not.toHaveBeenCalled()
    expect(fixture.states.get(ACTIVE_RUNTIME_ID)?.messages.map(message => message.id)).toEqual([
      'user-1',
      'assistant-1'
    ])

    // Once the runtime is genuinely empty the same empty page is authoritative
    // again. It would be deduped away had the ignored read left a signature.
    publishSessionState(ACTIVE_RUNTIME_ID, { ...fixture.state, messages: [] })

    await fixture.refresh()

    expect(fixture.updateSessionState).toHaveBeenCalledTimes(1)
  })

  // Branch → Enter: resumeSession names the branch as selected before the
  // active runtime leaves the parent. A reconcile in that gap paired the
  // parent's runtime with the branch's stored id and re-keyed the runtime; the
  // parent's next session.info then read as a branch → parent compression
  // rotation and the route-follow effect dragged the view back onto the parent.
  it('active pane: a runtime bound to another stored session is mid-switch and is not reconciled', async () => {
    const fixture = makeRefresh()

    publishSessionState(
      ACTIVE_RUNTIME_ID,
      createClientSessionState('stored-other', [
        { id: 'other-user', parts: [{ text: 'elsewhere', type: 'text' }], role: 'user' }
      ])
    )
    vi.mocked(getLatestSessionMessages).mockClear()
    vi.mocked(getLatestSessionMessages).mockResolvedValue(emptyPage() as never)

    await fixture.refresh()

    expect(getLatestSessionMessages).not.toHaveBeenCalled()
    expect(fixture.updateSessionState).not.toHaveBeenCalled()
  })

  it('tile: keeps the transcript and records no signature for the ignored page', async () => {
    const runtimeId = 'runtime-tile'
    const storedId = 'stored-tile'
    const signatureRef = { current: new Map<string, string>() }

    $activeSessionId.set(ACTIVE_RUNTIME_ID)
    publishSessionState(runtimeId, createClientSessionState(storedId, populated()))
    vi.mocked(getLatestSessionMessages).mockResolvedValue(emptyPage(storedId) as never)

    const updateSessionState = vi.fn()

    await reconcileTileTranscriptsForTest({
      requestSequenceRef: { current: 0 },
      signatureRef,
      tiles: [{ runtimeId, storedSessionId: storedId }],
      updateSessionState
    })

    expect(updateSessionState).not.toHaveBeenCalled()
    expect(signatureRef.current.size).toBe(0)
  })

  it('post-turn hydrate: an empty page is not the answer, the next attempt is', async () => {
    vi.useFakeTimers()
    const fixture = makeRefresh()

    fixture.state.messages = populated()
    publishSessionState(ACTIVE_RUNTIME_ID, fixture.state)
    vi.mocked(getLatestSessionMessages)
      .mockResolvedValueOnce(emptyPage() as never)
      .mockResolvedValueOnce(transcript('a newer answer') as never)

    const hydrated = hydrateStoredSessionTranscript({
      attempts: 2,
      storedSessionId: ACTIVE_STORED_ID,
      runtimeSessionId: ACTIVE_RUNTIME_ID,
      storedProfile: 'default',
      updateSessionState: fixture.updateSessionState
    })

    await vi.advanceTimersByTimeAsync(250)
    await hydrated

    expect(fixture.updateSessionState).toHaveBeenCalledTimes(1)
    expect(
      fixture.states
        .get(ACTIVE_RUNTIME_ID)
        ?.messages.flatMap(message => message.parts.map(part => ('text' in part ? part.text : '')))
    ).toContain('a newer answer')
  })

  it('seeds an LRU-evicted paging entry on signature-matched active and tile refreshes without clobbering existing boundaries', async () => {
    clearTranscriptTailPaging()
    const owner = { connectionId: 'local', profile: 'default' }
    const latestPage = (sessionId: string) => ({
      messages: [
        { content: 'q', id: 181, role: 'user' as const, timestamp: 1 },
        { content: 'a', id: 182, role: 'assistant' as const, timestamp: 2 }
      ],
      pagination: {
        has_more: true,
        limit: 120,
        next_cursor: 'cursor-181',
        offset: 0,
        order: 'latest' as const,
        returned: 2
      },
      profile: 'default',
      session_id: sessionId
    })

    // Simulate real getLatestSessionMessages honoring the explicit tailCapture option.
    vi.mocked(getLatestSessionMessages).mockImplementation(async (id: string, _profile, options) => {
      const page = latestPage(id)

      if (options?.tailCapture) {
        options.tailCapture.capture(id, page, owner, owner)
      } else {
        recordTranscriptTail(id, page, owner, owner)
      }

      return page as never
    })

    // 1. Active pane: first refresh populates signature; clearTranscriptTailPaging simulates LRU eviction.
    const fixture = makeRefresh(() => owner)
    await fixture.refresh()
    expect(fixture.updateSessionState).toHaveBeenCalledTimes(1)
    expect(transcriptTailState(ACTIVE_STORED_ID, owner)?.nextCursor).toBe('cursor-181')

    clearTranscriptTailPaging()
    expect(transcriptTailState(ACTIVE_STORED_ID, owner)).toBeUndefined()

    // Signature now matches so updateSessionState is skipped, yet the missing tail entry must be restored.
    await fixture.refresh()
    expect(fixture.updateSessionState).toHaveBeenCalledTimes(1)
    expect(transcriptTailState(ACTIVE_STORED_ID, owner)).toMatchObject({
      cursorBacked: true,
      nextCursor: 'cursor-181',
      possiblyTruncated: true
    })

    // Existing deeper backfill boundary on the active session stays untouched on a signature-matched refresh.
    recordTranscriptBackfillPage(
      ACTIVE_STORED_ID,
      {
        messages: [{ content: 'older', id: 61, role: 'user' as const }],
        pagination: { has_more: true, limit: 120, next_cursor: 'cursor-61', offset: 0, order: 'latest', returned: 1 }
      },
      owner,
      { usedCursor: true }
    )
    await fixture.refresh()
    expect(transcriptTailState(ACTIVE_STORED_ID, owner)?.nextCursor).toBe('cursor-61')

    // 2. Inactive tile: signature already matches, but tail LRU evicted TILE_STORED_ID.
    const TILE_STORED_ID = 'stored-tile-evicted'
    const TILE_RUNTIME_ID = 'runtime-tile-evicted'
    const tileSignatureRef = { current: new Map<string, string>() }
    const tilePage = latestPage(TILE_STORED_ID)
    tileSignatureRef.current.set(`tile:${TILE_STORED_ID}`, sessionMessagesSignature(tilePage.messages))
    expect(transcriptTailState(TILE_STORED_ID, owner)).toBeUndefined()

    const tileUpdate = vi.fn()
    await act(async () => {
      await reconcileTileTranscriptsForTest({
        requestSequenceRef: { current: 0 },
        signatureRef: tileSignatureRef,
        tiles: [{ runtimeId: TILE_RUNTIME_ID, storedSessionId: TILE_STORED_ID }],
        updateSessionState: tileUpdate
      })
    })
    expect(tileUpdate).not.toHaveBeenCalled()
    expect(transcriptTailState(TILE_STORED_ID, owner)).toMatchObject({
      cursorBacked: true,
      nextCursor: 'cursor-181',
      possiblyTruncated: true
    })

    // Existing rewound offset boundary on the tile stays untouched on a signature-matched refresh.
    expect(rewindTranscriptTail(TILE_STORED_ID, 1, owner)).toBe(true)
    expect(transcriptTailState(TILE_STORED_ID, owner)?.nextCursor).toBeUndefined()
    await act(async () => {
      await reconcileTileTranscriptsForTest({
        requestSequenceRef: { current: 0 },
        signatureRef: tileSignatureRef,
        tiles: [{ runtimeId: TILE_RUNTIME_ID, storedSessionId: TILE_STORED_ID }],
        updateSessionState: tileUpdate
      })
    })
    expect(transcriptTailState(TILE_STORED_ID, owner)?.nextCursor).toBeUndefined()
    expect(transcriptTailState(TILE_STORED_ID, owner)?.nextOffset).toBe(1)
  })
})
