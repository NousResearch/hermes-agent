import { type GatewayEvent, JsonRpcGatewayError } from '@hermes/shared'
import { QueryClient } from '@tanstack/react-query'
import { act, cleanup, render, renderHook } from '@testing-library/react'
import { useRef } from 'react'
import { MemoryRouter } from 'react-router'
import { afterEach, expect, it, vi } from 'vitest'

const testOverrides = vi.hoisted(() => ({
  requestGatewayForAgent: null as null | ((...args: unknown[]) => Promise<unknown>),
  resolveSessionOwner: null as null | ((id: null | string) => Promise<unknown>)
}))

vi.mock('@/app/session/hooks/use-session-actions/utils', async importOriginal => {
  const actual = await importOriginal<Record<string, (...args: unknown[]) => Promise<unknown>>>()

  return {
    ...actual,
    resolveSessionOwner: (id: null | string) =>
      testOverrides.resolveSessionOwner ? testOverrides.resolveSessionOwner(id) : actual.resolveSessionOwner(id)
  }
})

vi.mock('@/store/gateway', async importOriginal => {
  const actual = await importOriginal<Record<string, (...args: unknown[]) => Promise<unknown>>>()

  return {
    ...actual,
    requestGatewayForAgent: (...args: unknown[]) =>
      testOverrides.requestGatewayForAgent
        ? testOverrides.requestGatewayForAgent(...args)
        : actual.requestGatewayForAgent(...args)
  }
})

import { SimplifiedSessionList } from '@/app/chat/sidebar/simplified-session-list'
import { useMessageStream } from '@/app/session/hooks/use-message-stream'
import { stoppedTurnState } from '@/app/session/hooks/use-prompt-actions/stop-turn'
import { captureSubmissionDestination } from '@/app/session/hooks/use-prompt-actions/submission-destination'
import { useSessionStateCache } from '@/app/session/hooks/use-session-state-cache'
import { StableNavigateProvider } from '@/app/stable-navigate'
import { RootTooltipProvider } from '@/components/ui/tooltip'
import { setPrimaryGateway, setPrimaryGatewayConnectionId } from '@/store/gateway'
import { $sessionsChangeTick } from '@/store/live-sync'
import {
  $activeSessionId,
  $connection,
  $selectedStoredSessionId,
  $sessions,
  $unreadFinishedSessionIds,
  setAwaitingResponse,
  setBusy,
  setMessages
} from '@/store/session'
import { recordSessionSubmitScope } from '@/store/session-live-source'
import {
  $sessionStates,
  $sessionTiles,
  clearAllSessionStates,
  parkedReconnects,
  reconcileBusyStatesOnReconnect,
  recordSessionEventScope
} from '@/store/session-states'
import { $sessionSeenCounts, $unreadFinishedMarkers } from '@/store/session-unread'
import { makeSessionInfo } from '@/test/session-info'

import { createSessionRpcDispatcher } from '../session-rpc-dispatcher'

import { rehydrateLiveSessionStatuses, resetLiveRuntimeTracking, useBackgroundSync } from './use-background-sync'
import { useSessionTileDelegate } from './use-session-tile-delegate'

const noop = async () => undefined
const id = 'background'
const foreground = 'elsewhere'
const tool = { name: 'todo_list', tool_id: 'first' }

function setup(profile = 'default') {
  const chat = makeSessionInfo({ id, title: id, profile, source: 'local', message_count: 2 })
  $activeSessionId.set(foreground)
  $selectedStoredSessionId.set(foreground)
  $sessions.set([chat])
  const queryClient = new QueryClient()
  const { result } = renderHook(() => {
    const cache = useSessionStateCache({
      activeSessionId: foreground,
      selectedStoredSessionId: foreground,
      busyRef: useRef(false),
      setBusy,
      setAwaitingResponse,
      setMessages
    })
    useSessionTileDelegate({
      ...cache,
      archiveSession: noop,
      branchLoadedSession: async () => false,
      branchStoredSession: noop,
      executeSlashCommand: async () => false,
      removeSession: noop,
      requestGateway: vi.fn()
    })
    const stream = useMessageStream({
      ...cache,
      queryClient,
      hydrateFromStoredSession: noop,
      refreshHermesConfig: noop,
      refreshSessions: noop
    })
    return { cache, stream }
  })
  const { container } = render(
    <MemoryRouter>
      <StableNavigateProvider>
        <RootTooltipProvider>
          <SimplifiedSessionList
            activeSessionId={foreground}
            ambiguousIds={new Set()}
            onArchiveSession={noop}
            onBranchSession={noop}
            onDeleteSession={noop}
            onResumeSession={noop}
            onUpdate={noop}
            pinnedIds={new Set()}
            sessions={[chat]}
          />
        </RootTooltipProvider>
      </StableNavigateProvider>
    </MemoryRouter>
  )
  const cached = () => result.current.cache.sessionStateByRuntimeIdRef.current.get(id)
  const event = (type: GatewayEvent['type'], payload: GatewayEvent['payload'] = {}, generation = 2) =>
    act(() =>
      result.current.stream.handleGatewayEvent({
        session_id: id,
        admission_id: 'turn',
        authority_epoch: 1,
        execution_generation: generation,
        type,
        payload
      })
    )
  const start = () => {
    result.current.cache.ensureSessionState(id, id)
    event('message.start')
  }
  const poll = (
    status: 'working' | 'waiting' | 'idle' | 'absent',
    baseline = $sessionStates.get(),
    connectionId: null | string = null
  ) => {
    const sessions = status === 'absent' ? [] : [{ id, session_key: id, status }]
    act(() => rehydrateLiveSessionStatuses({ sessions }, Date.now(), 'default', baseline, connectionId))
  }
  const check = (step: string, row: 'working' | 'needs-input' | 'unread' | 'idle', cold = false) => {
    const busy = row === 'working' || row === 'needs-input'
    const unread = row === 'unread'
    const actual = {
      row: container.querySelector('.portal-row-mark')?.getAttribute('data-state'),
      busy: $sessionStates.get()[id]?.busy,
      cached: cached()?.busy,
      unread: $unreadFinishedSessionIds.get().includes(id),
      marker: $unreadFinishedMarkers.get()[profile]?.includes(id) ?? false
    }
    expect.soft(actual, step).toEqual({ row, busy, cached: cold ? undefined : busy, unread, marker: unread })
  }
  return { cache: result.current.cache, cached, check, event, poll, start }
}

/** Mount the hook that owns the live-status poll on the production dispatcher, and let its first poll settle. */
async function mountBackgroundSync(
  cache: ReturnType<typeof setup>['cache'],
  { activeConnectionId, focused = null }: { activeConnectionId: string; focused?: null | string }
) {
  const ambientRequest = async () => ({ sessions: [] }) as never
  const requestGateway = createSessionRpcDispatcher({ ...cache, ambientRequest })
  renderHook(() =>
    useBackgroundSync({
      activeConnectionId,
      activeGatewayProfile: 'default',
      activeIsMessaging: false,
      activeSessionId: focused,
      activeStoredSessionId: focused,
      freshDraftReady: false,
      gatewayState: 'open',
      refreshActiveTranscript: noop,
      refreshCronJobs: noop,
      refreshCurrentModel: noop,
      refreshHermesConfig: noop,
      refreshMessagingSessions: noop,
      refreshSessions: noop,
      requestGateway,
      updateSessionState: cache.updateSessionState
    })
  )
  await settlePolls()
}

const settlePolls = () => act(async () => new Promise<void>(resolve => setTimeout(resolve)))

/** The gateway broadcast that makes the window read its live statuses again. */
async function pollAgain() {
  act(() => $sessionsChangeTick.set($sessionsChangeTick.get() + 1))
  await settlePolls()
}

afterEach(() => {
  cleanup()
  testOverrides.requestGatewayForAgent = null
  testOverrides.resolveSessionOwner = null
  setPrimaryGateway(null)
  setPrimaryGatewayConnectionId(null)
  vi.unstubAllGlobals()
  clearAllSessionStates()
  resetLiveRuntimeTracking()
  $sessions.set([])
  $sessionTiles.set([])
  $activeSessionId.set(null)
  $connection.set(null)
  $selectedStoredSessionId.set(null)
  $unreadFinishedMarkers.set({})
  $sessionSeenCounts.set({})
  $unreadFinishedSessionIds.set([])
  // Submit records outlive all of the above; one that names no gateway forgets the last.
  recordSessionSubmitScope(id, { connectionId: '', profile: '' })
})

it.each(['normal', 'reconnected', 'snapshot only', 'bound only'])('keeps Working through tool writes: %s', mode => {
  const { cache, cached, check, event, poll, start } = setup()
  if (mode === 'bound only') {
    cache.ensureSessionState(id, id)
  } else if (mode !== 'snapshot only') {
    start()
    check('message.start', 'working')
  }
  if (mode === 'reconnected') {
    act(() => reconcileBusyStatesOnReconnect())
    check('socket reset', 'idle')
  }
  poll('working')
  check('live snapshot', 'working', mode === 'snapshot only')
  event('tool.start', tool)
  check('tool.start', 'working')
  expect.soft(cached()?.storedSessionId).toBe(id)
  poll('working')
  event('tool.complete', { ...tool, result: 'ok' })
  check('tool.complete', 'working')
  expect(cached()?.messages.length).toBeGreaterThan(0)
  const stale = $sessionStates.get()
  event('message.complete', { text: 'Done' })
  check('message.complete', 'unread')
  poll('working', stale)
  check('stale working', 'unread')
})

it('keeps an idle snapshot settled through a late tool write', () => {
  const { check, event, poll, start } = setup()
  start()
  event('tool.start', tool)
  poll('idle')
  check('idle snapshot', 'unread')
  event('tool.complete', { ...tool, result: 'ok' })
  check('late completion', 'unread')
})

it('carries a cold waiting claim into the first tool event without resuming the chat', () => {
  const { cache, check, event, poll } = setup()
  poll('waiting')
  check('waiting snapshot', 'needs-input', true)
  event('tool.start', tool)
  check('waiting tool', 'needs-input')
  expect(cache.getRuntimeIdForStoredSession(id)).toBeNull()
  poll('working')
  check('resumed', 'working')
  cache.ensureSessionState(id, id)
  expect(cache.getRuntimeIdForStoredSession(id)).toBe(id)
})

it('keeps waiting through progress and settles a reaped turn even when a tool arrives late', () => {
  const { check, event, poll, start } = setup()
  start()
  poll('waiting')
  event('tool.start', tool)
  check('waiting', 'needs-input')
  poll('working')
  check('resumed', 'working')
  const stale = $sessionStates.get()
  event('tool.start', { ...tool, tool_id: 'second' })
  poll('absent', stale)
  check('stale absence', 'working')
  poll('absent')
  check('reaped', 'unread')
  event('tool.complete', { ...tool, result: 'ok' })
  check('late tool', 'unread')
})

it('does not settle another gateway’s same-id turn from a local snapshot', () => {
  const { check, poll, start } = setup()
  start()
  poll('working')
  recordSessionEventScope({ session_id: id, connectionId: 'other', profile: 'default' })
  poll('waiting')
  check('different owner', 'working')
  poll('absent')
  check('different owner disappeared', 'working')
  poll('waiting', $sessionStates.get(), 'other')
  check('own snapshot', 'needs-input')
  poll('absent')
  check('unrelated empty snapshot', 'needs-input')
})

it('waits for the reconnecting owner’s poll even when the focused row only names a profile', async () => {
  const { cache, check, event, poll, start } = setup()
  const connectionId = 'homelab'
  const request = vi.fn(async () => ({ sessions: [{ id, session_key: id, status: 'working' }] }))
  act(() => {
    setPrimaryGateway({ connectionState: 'open', request } as never, 'default')
    setPrimaryGatewayConnectionId(connectionId, 'remote')
    $sessions.set([...$sessions.get(), makeSessionInfo({ id: foreground, profile: 'default' })])
    recordSessionEventScope({ session_id: id, connectionId, profile: 'default' })
  })
  start()
  act(() => reconcileBusyStatesOnReconnect({ connectionId, primary: true }))
  check('socket reset', 'idle')
  poll('absent', $sessionStates.get(), 'other')
  check('foreign poll cannot confirm completion', 'idle')

  await mountBackgroundSync(cache, { activeConnectionId: connectionId, focused: foreground })
  expect(request).toHaveBeenCalledWith('session.active_list', {})
  check('primary snapshot', 'working')
  event('tool.start', tool)
  check('primary stream', 'working')
})

it('does not give a recycled runtime another chat’s live status', () => {
  const { cache, cached, poll } = setup()
  poll('waiting')
  const expected = { storedSessionId: 'different', busy: false, needsInput: false }
  expect(cache.ensureSessionState(id, 'different')).toMatchObject(expected)
  poll('working')
  expect(cached()).toMatchObject(expected)
  poll('absent')
  expect($unreadFinishedSessionIds.get()).not.toContain('different')
})

it('does not seed an incoming foreign runtime from a same-id snapshot', () => {
  const { cache, poll } = setup()
  poll('working')
  recordSessionEventScope({ session_id: id, connectionId: 'other', profile: 'default' })
  expect(cache.ensureSessionState(id)).toMatchObject({ busy: false, storedSessionId: null })
})

it('keeps Stop latched until a new execution starts and ignores stale tool frames', () => {
  const { cache, cached, event, poll, start } = setup()
  start()
  act(() => {
    cache.updateSessionState(id, stoppedTurnState)
  })
  poll('working')
  expect($sessionStates.get()[id]).toMatchObject({ busy: false, interrupted: true })
  event('message.start', {}, 3)
  expect(cached()).toMatchObject({ busy: true, interrupted: false })
  const running = cached()
  event('tool.start', tool, 2)
  expect(cached()).toBe(running)
})

it.each([
  { answer: 'an empty list', polled: 'remote-a', row: 'idle' },
  { answer: 'method not found', polled: 'remote-a', row: 'idle' },
  { answer: 'method not found', polled: 'local', row: 'unread' },
  { answer: 'a server error', polled: 'local', row: 'idle' },
  { answer: 'a dropped socket', polled: 'local', row: 'idle' }
] as const)('leaves a parked local turn $row when $polled answers active_list with $answer', async scenario => {
  const { cache, check, poll, start } = setup()
  act(() => {
    recordSessionEventScope({ session_id: id, connectionId: 'local', profile: 'default' })
    $selectedStoredSessionId.set('hidden')
  })
  start()
  act(() => reconcileBusyStatesOnReconnect({ connectionId: 'local', primary: true }))
  check('parked local turn', 'idle')

  // The owner is unknown when the poll is sent; the dispatcher finds it first.
  testOverrides.resolveSessionOwner = vi.fn(async () => ({ connectionId: scenario.polled, profile: 'default' }))
  const agentRequest = vi.fn(async (connectionId: unknown, _profile: unknown, method: unknown) => {
    if (connectionId !== scenario.polled || method !== 'session.active_list') {
      return new Promise(() => {})
    }
    if (scenario.answer === 'method not found') {
      throw new JsonRpcGatewayError('Method not found', { code: -32601 })
    }
    if (scenario.answer === 'a server error') {
      throw new JsonRpcGatewayError('Internal error', { code: -32603 })
    }
    if (scenario.answer === 'a dropped socket') {
      throw new Error('WebSocket closed')
    }
    return { sessions: [] }
  })
  testOverrides.requestGatewayForAgent = agentRequest

  await mountBackgroundSync(cache, { activeConnectionId: 'local' })
  expect(agentRequest).toHaveBeenCalledWith(scenario.polled, 'default', 'session.active_list', {})
  // A gateway that just failed to answer waits for the next poll.
  const asked = agentRequest.mock.calls.filter(
    ([connectionId, , method]) => connectionId === scenario.polled && method === 'session.active_list'
  )
  expect(asked).toHaveLength(1)
  check('first poll', scenario.row)
  poll('absent', $sessionStates.get(), 'local')
  check('own empty list', 'unread')
})

it.each([
  { turn: 'finished while disconnected', rows: [], row: 'unread' },
  { turn: 'is still running', rows: [{ id, session_key: id, status: 'working' }], row: 'working' }
] as const)('asks for a parked turn of another profile on the shared gateway: it $turn', async ({ row, rows }) => {
  const { cache, check, event, start } = setup('work')
  // `work` also runs a turn this window never tracked; nothing here would ever clear it again.
  const work = { sessions: [...rows, { id: 'untracked', session_key: 'untracked', status: 'working' }] }
  const request = vi.fn(async (_method: string, params: { profile?: string }) =>
    params.profile === 'work' ? work : { sessions: [] }
  )
  const asked = () => request.mock.calls.filter(([, params]) => params.profile === 'work').length
  vi.stubGlobal('hermesDesktop', { getConnectionFor: async () => ({ sharedRemote: true }) })
  act(() => {
    setPrimaryGateway({ connectionState: 'open', request } as never, 'default')
    setPrimaryGatewayConnectionId('homelab', 'remote')
    $sessions.set([...$sessions.get(), makeSessionInfo({ id: foreground, profile: 'default' })])
    recordSessionEventScope({ session_id: id, connectionId: 'homelab', profile: 'work' })
  })
  start()
  act(() => reconcileBusyStatesOnReconnect({ connectionId: 'homelab', primary: true }))
  check('socket reset', 'idle')

  await mountBackgroundSync(cache, { activeConnectionId: 'homelab', focused: foreground })
  expect(request).toHaveBeenCalledWith('session.active_list', {})
  check('own profile answered', row)
  expect($sessionStates.get().untracked).toBeUndefined()
  expect(asked()).toBe(1)

  // Settled or revived, the turn no longer waits on an answer.
  await pollAgain()
  expect(asked()).toBe(1)
  if (row === 'working') {
    event('tool.start', tool)
    check('tool event', 'working')
    event('message.complete', { text: 'Done' })
    check('completion', 'unread')
  }
})

it('settles only the parked turn from a parked-only read and leaves its neighbour to the next full read', () => {
  const { cache, check, start } = setup()
  const neighbour = 'neighbour'
  const read = (working: string[], parkedOnly: boolean) =>
    act(() => {
      const sessions = working.map(key => ({ id: key, session_key: key, status: 'working' as const }))
      const askedFor = parkedOnly ? new Set(parkedReconnects.values()) : undefined
      rehydrateLiveSessionStatuses({ sessions }, Date.now(), 'default', $sessionStates.get(), 'homelab', askedFor)
    })
  start()
  read([id, neighbour], false)
  act(() => reconcileBusyStatesOnReconnect())
  // The neighbour's stream resumes before the read answers, so it is no longer parked.
  act(() => {
    cache.updateSessionState(neighbour, state => ({ ...state, busy: true }), neighbour)
  })

  read([], true)
  check('parked turn', 'unread')
  expect($sessionStates.get()[neighbour]?.busy).toBe(true)
  read([], false)
  expect($sessionStates.get()[neighbour]?.busy).toBe(false)
})

it.each([
  { selected: 'keeps failing', resolve: async () => ({ connectionId: 'remote-a', profile: 'default' }) },
  { selected: 'cannot be named', resolve: async () => Promise.reject(new Error('Profile lookup failed')) }
])('settles a parked turn from its own gateway while the selected one $selected', async ({ resolve }) => {
  const { cache, check, start } = setup()
  act(() => {
    recordSessionEventScope({ session_id: id, connectionId: 'local', profile: 'default' })
    $selectedStoredSessionId.set('hidden')
  })
  start()
  act(() => reconcileBusyStatesOnReconnect({ connectionId: 'local', primary: true }))

  testOverrides.resolveSessionOwner = resolve
  const own = vi.fn<() => Promise<unknown>>().mockRejectedValueOnce(new Error('WebSocket closed'))
  testOverrides.requestGatewayForAgent = vi.fn(async (connectionId: unknown, _profile: unknown, method: unknown) => {
    if (connectionId === 'local' && method === 'session.active_list') {
      return own()
    }
    throw new Error('Hermes gateway unavailable')
  })

  await mountBackgroundSync(cache, { activeConnectionId: 'local' })
  expect(own).toHaveBeenCalledOnce()
  check('neither gateway answered', 'idle')
  own.mockResolvedValue({ sessions: [] })
  await pollAgain()
  check('own gateway answered', 'unread')
})

it.each(['submitted', 'polled'])(
  'asks this device about a %s local turn, not a remote primary of the same name',
  async known => {
    const { cache, check } = setup()
    const working = { sessions: [{ id, session_key: id, status: 'working' as const }] }
    const remote = vi.fn(async () => ({ sessions: [] }))
    const local = vi.fn(async (connectionId: unknown, _profile: unknown, method: unknown) =>
      connectionId === 'local' && method === 'session.active_list' ? working : { sessions: [] }
    )
    testOverrides.requestGatewayForAgent = local
    act(() => {
      setPrimaryGateway({ connectionState: 'open', request: remote } as never, 'default')
      setPrimaryGatewayConnectionId('homelab', 'remote')
      $selectedStoredSessionId.set(null)
      // No event has named the turn's gateway yet: only its own submit, or one poll, has.
      if (known === 'submitted') {
        recordSessionSubmitScope(id, { connectionId: 'local', profile: 'default' })
        cache.updateSessionState(id, state => ({ ...state, busy: true }), id)
      } else {
        rehydrateLiveSessionStatuses(working, Date.now(), 'default', $sessionStates.get(), 'local')
      }
    })
    check('running', 'working', known === 'polled')
    act(() => reconcileBusyStatesOnReconnect({ connectionId: 'homelab', primary: true }))
    check('remote reconnect', 'idle', known === 'polled')

    await mountBackgroundSync(cache, { activeConnectionId: 'homelab' })
    check('own gateway answered', 'working', known === 'polled')
    expect(local).toHaveBeenCalledWith('local', 'default', 'session.active_list', {})
  }
)

it.each([
  { next: 'working', row: 'working' },
  { next: 'idle', row: 'unread' }
] as const)('keeps asking the profile that owns a queued turn until it is $next', async ({ next, row }) => {
  const { cache, check } = setup('work')
  let status: 'idle' | 'starting' | 'working' = 'starting'
  const lists = vi.fn(async (_connectionId: unknown, profile: unknown, method: unknown) => ({
    sessions: profile === 'work' && method === 'session.active_list' ? [{ id, session_key: id, status }] : []
  }))
  testOverrides.requestGatewayForAgent = lists
  act(() => {
    setPrimaryGateway({ connectionState: 'open', request: async () => ({ sessions: [] }) } as never, 'default')
    setPrimaryGatewayConnectionId('local', 'local')
    $connection.set({ connectionId: 'local', mode: 'local' } as never)
    $sessions.set([...$sessions.get(), makeSessionInfo({ id: foreground, profile: 'default' })])
    // The chat's row names only a profile; the window is on `default`.
    recordSessionSubmitScope(id, captureSubmissionDestination(id, vi.fn()).source)
    cache.updateSessionState(id, state => ({ ...state, busy: true }), id)
  })
  act(() => reconcileBusyStatesOnReconnect({ connectionId: 'local', primary: true }))

  await mountBackgroundSync(cache, { activeConnectionId: 'local', focused: foreground })
  check('still queued', 'idle')
  expect(lists).toHaveBeenCalledWith('local', 'work', 'session.active_list', {})
  status = next
  await pollAgain()
  check('own profile answered', row)
})

it.each([
  ['local', null],
  [null, 'local']
])('reaps a vanished local turn when the polls name the gateway %s, then %s', (before, after) => {
  const { check, poll } = setup()
  poll('working', undefined, before)
  check('listed', 'working', true)
  poll('absent', undefined, after)
  check('gone', 'unread', true)
})

it('ignores a late answer about a turn the next reconnect parked', async () => {
  const { cache, check, start } = setup()
  act(() => {
    recordSessionEventScope({ session_id: id, connectionId: 'local', profile: 'default' })
    $selectedStoredSessionId.set('hidden')
  })
  start()
  act(() => reconcileBusyStatesOnReconnect({ connectionId: 'local', primary: true }))

  const answers: ((list: unknown) => void)[] = []
  testOverrides.resolveSessionOwner = async () => ({ connectionId: 'remote-a', profile: 'default' })
  testOverrides.requestGatewayForAgent = vi.fn(async (connectionId: unknown, _profile: unknown, method: unknown) => {
    if (connectionId === 'local' && method === 'session.active_list') {
      return new Promise(resolve => answers.push(resolve))
    }
    throw new Error('Hermes gateway unavailable')
  })
  await mountBackgroundSync(cache, { activeConnectionId: 'local' })
  expect(answers).toHaveLength(1)

  // The first turn ends, a second starts, and another drop parks that one.
  start()
  check('next turn', 'working')
  act(() => reconcileBusyStatesOnReconnect({ connectionId: 'local', primary: true }))
  answers[0]({ sessions: [] })
  await settlePolls()
  check('answer from before the second drop', 'idle')

  await pollAgain()
  answers[1]({ sessions: [] })
  await settlePolls()
  check('answer about this turn', 'unread')
})

it('reads live statuses again after each reconnect reconcile clears a quiet running turn', async () => {
  const { cache, check, start } = setup()
  const connectionId = 'homelab'
  const answers: ((list: unknown) => void)[] = []
  const request = vi.fn((method: string) =>
    method === 'session.active_list' ? new Promise(resolve => answers.push(resolve)) : Promise.resolve({})
  )
  const working = { sessions: [{ id, session_key: id, status: 'working' }] }
  act(() => {
    setPrimaryGateway({ connectionState: 'open', request } as never, 'default')
    setPrimaryGatewayConnectionId(connectionId, 'remote')
    $sessions.set([...$sessions.get(), makeSessionInfo({ id: foreground, profile: 'default' })])
    recordSessionEventScope({ session_id: id, connectionId, profile: 'default' })
  })
  start()
  await mountBackgroundSync(cache, { activeConnectionId: connectionId, focused: foreground })
  expect(answers).toHaveLength(1)

  // The socket came back: the first read is already out when the reconcile clears busy.
  act(() => reconcileBusyStatesOnReconnect({ connectionId, primary: true }))
  check('socket reset', 'idle')
  answers[0](working)
  await settlePolls()
  check('read from before the reset', 'idle')

  // A quiet tool call sends no stream event and no change broadcast to ask again.
  expect(answers).toHaveLength(2)
  answers[1](working)
  await settlePolls()
  check('read from after the reset', 'working')

  // A later reconcile of the same reconnect finds no read in flight.
  act(() => reconcileBusyStatesOnReconnect({ connectionId, primary: true }))
  check('second reset', 'idle')
  await settlePolls()
  expect(answers).toHaveLength(3)
  answers[2](working)
  await settlePolls()
  check('read after the second reset', 'working')
})

it('does not reap a runtime rebound to another busy chat before an empty poll', () => {
  const { cache, cached, poll } = setup()
  poll('working')
  act(() => {
    cache.updateSessionState(
      id,
      state => ({ ...state, storedSessionId: 'other-chat', busy: true, needsInput: false }),
      'other-chat'
    )
  })
  poll('absent')
  expect(cached()).toMatchObject({ storedSessionId: 'other-chat', busy: true })
  expect($unreadFinishedSessionIds.get()).not.toContain('other-chat')
})

it('skips a conflicting snapshot instead of overwriting the mirror or rekeying a held tile', () => {
  const { cache, cached, poll } = setup()
  act(() => {
    $sessionTiles.set([{ runtimeId: id, storedSessionId: 'different' }])
    cache.updateSessionState(
      id,
      state => ({ ...state, storedSessionId: 'different', busy: false, needsInput: false }),
      'different'
    )
  })
  poll('working')
  expect(cached()).toMatchObject({ storedSessionId: 'different', busy: false })
  expect($sessionStates.get()[id]).toMatchObject({ storedSessionId: 'different', busy: false })
  expect($sessionTiles.get()[0]?.storedSessionId).toBe('different')
})

it('keeps a snapshot-only parked completion scoped to its originating gateway', () => {
  const { check, poll } = setup()
  poll('working', $sessionStates.get(), 'homelab')
  act(() => reconcileBusyStatesOnReconnect())
  check('parked', 'idle', true)
  poll('absent', $sessionStates.get(), 'other')
  check('foreign empty poll cannot confirm', 'idle', true)
  poll('absent', $sessionStates.get(), 'homelab')
  check('owning empty poll confirms', 'unread', true)
})

it('blocks foreign working polls and parked waiting reaps while preserving owner recovery', () => {
  const { check, event, poll } = setup()
  poll('working', $sessionStates.get(), 'homelab')
  act(() => reconcileBusyStatesOnReconnect())
  poll('working', $sessionStates.get(), 'other')
  check('foreign working poll ignored before revive', 'idle', true)
  poll('working', $sessionStates.get(), 'homelab')
  check('owning working poll revives', 'working', true)

  act(() => reconcileBusyStatesOnReconnect())
  poll('working', $sessionStates.get(), 'other')
  check('foreign working poll ignored', 'idle', true)
  act(() =>
    rehydrateLiveSessionStatuses(
      { sessions: [{ id: 'foreign-rt', session_key: id, status: 'working' }] },
      Date.now(),
      'default',
      $sessionStates.get(),
      'other'
    )
  )
  expect($sessionStates.get()['foreign-rt']).toBeUndefined()
  act(() =>
    rehydrateLiveSessionStatuses(
      { sessions: [{ id, session_key: 'foreign-stored', status: 'working' }] },
      Date.now(),
      'default',
      $sessionStates.get(),
      'other'
    )
  )
  expect($sessionStates.get()[id]?.storedSessionId).toBe(id)
  check('foreign runtime same stored id ignored', 'idle', true)
  poll('absent', $sessionStates.get(), 'homelab')
  check('owning empty poll still confirms', 'unread', true)

  poll('working', $sessionStates.get(), 'other')
  event('message.complete', { text: 'Done' })
  poll('waiting', $sessionStates.get(), 'homelab')
  act(() => reconcileBusyStatesOnReconnect())
  poll('absent', $sessionStates.get(), 'other')
  expect($sessionStates.get()[id]?.needsInput).toBe(true)
  poll('absent', $sessionStates.get(), 'homelab')
  expect($sessionStates.get()[id]?.needsInput).toBe(false)
})

it('retains a rotated stored id after an in-flight update so a later empty poll can reap it', () => {
  const { cache, cached, event, poll } = setup()
  const rotated = 'rotated'
  poll('working')
  act(() => {
    cache.updateSessionState(
      id,
      state => ({ ...state, storedSessionId: rotated, busy: true, needsInput: false }),
      rotated
    )
  })
  const baseline = $sessionStates.get()
  event('tool.start', tool)
  const withTool = cached()
  expect($sessionStates.get()[id]).not.toBe(baseline[id])
  act(() =>
    rehydrateLiveSessionStatuses(
      { sessions: [{ id, session_key: rotated, status: 'working' }] },
      Date.now(),
      'default',
      baseline
    )
  )
  expect(cached()).toBe(withTool)
  poll('absent')
  expect(cached()).toMatchObject({ storedSessionId: rotated, busy: false })
  expect($unreadFinishedSessionIds.get()).toContain(rotated)

  act(() => {
    cache.updateSessionState(id, state => ({ ...state, storedSessionId: id, busy: true, needsInput: false }), id)
  })
  poll('working')
  const beforeRebind = $sessionStates.get()
  act(() => {
    cache.updateSessionState(
      id,
      state => ({ ...state, storedSessionId: 'rebound', busy: true, needsInput: false }),
      'rebound'
    )
  })
  poll('working', beforeRebind)
  poll('absent')
  expect(cached()).toMatchObject({ storedSessionId: 'rebound', busy: true })
  expect($unreadFinishedSessionIds.get()).not.toContain('rebound')
})
