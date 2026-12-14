import { act, cleanup, render } from '@testing-library/react'
import { afterEach, expect, it } from 'vitest'

import { rehydrateLiveSessionStatuses as poll } from '@/app/contrib/hooks/use-background-sync'
import { useLiveWorkRoster } from '@/app/contrib/hooks/use-live-work-roster'
import { handleToolEvent } from '@/app/session/hooks/use-message-stream/gateway-event/tools'
import { delegateTaskPayloads } from '@/app/session/hooks/use-message-stream/utils'
import { useSessionStateCache } from '@/app/session/hooks/use-session-state-cache'
import {
  $backgroundRunningSessionIds,
  $backgroundStatusBySession,
  reconcileBackgroundProcesses
} from '@/store/composer-status'
import { gatewayRouteState } from '@/store/gateway'
import { $liveWorkRoster, setLiveWorkRosterRoutes, setLiveWorkRosterSource } from '@/store/live-work-roster'
import { $portalProjectSessions, markPortalProjectSessionsStale, portalProjectCacheKey } from '@/store/portal-projects'
import { $activeSessionId, $gatewayState, $sessions } from '@/store/session'
import { $sessionStates, recordSessionEventScope, runtimeSessionOwner } from '@/store/session-states'
import { $sessionSubagentSummaryById } from '@/store/session-subagent-summary'
import { $subagentsBySession, upsertSubagent } from '@/store/subagents'

// Acceptance cases for #169813, carried over from the review rounds of the
// first attempt (#169695). The invariant throughout: a runtime that still owns
// live work keeps its $sessionStates entry and stored-id binding; only a
// settled, unreferenced runtime leaves, and only on an ordinary LRU eviction.
// Nothing here infers "work ended" from the sidebar roster.

const R = 'rr'
const S = 'ss'

type Cache = ReturnType<typeof useSessionStateCache>

function mount() {
  let cache: Cache | null = null

  function Harness() {
    cache = useSessionStateCache({
      activeSessionId: null,
      busyRef: { current: false },
      selectedStoredSessionId: null,
      setAwaitingResponse: () => {},
      setBusy: () => {},
      setMessages: () => {}
    })

    return null
  }

  const view = render(<Harness />)

  const add = (id: string, stored: string) =>
    cache!.updateSessionState(
      id,
      state => ({ ...state, messages: [{ id: 'm', parts: [{ text: 'done', type: 'text' }], role: 'assistant' }] }),
      stored
    )

  const start = (id = R, stored = S) => {
    add(id, stored)
    upsertSubagent(id, { goal: 'goal', status: 'running', subagent_id: 'sub' })
  }

  // 25 fresh settled chats push everything older out of the 24-entry LRU.
  const evict = () => {
    for (let i = 0; i < 25; i += 1) {
      add(`fill${i}`, `sf${i}`)
    }
  }

  return { add, cache: () => cache!, evict, start, view }
}

const state = () => $sessionStates.get()[R]
const childRows = () => $subagentsBySession.get()[R]
const processRows = () => $backgroundStatusBySession.get()[R]
const end = () => upsertSubagent(R, { status: 'completed', subagent_id: 'sub' })

afterEach(() => {
  cleanup()
  $activeSessionId.set(null)
  $sessionStates.set({})
  $backgroundStatusBySession.set({})
  $subagentsBySession.set({})
  $liveWorkRoster.set({})
  setLiveWorkRosterRoutes({})
  $sessions.set([])
  $portalProjectSessions.set({})
})

// r3: runtimes evicted while running were never revisited (32 -> 64 -> 96).
it.each(['running', 'completed'])('drops %s-then-settled runtimes on later evictions (r3)', first => {
  const { add } = mount()
  const counts: number[] = []

  for (let round = 0; round < 3; round += 1) {
    for (let i = 0; i < 32; i += 1) {
      const id = `child${round}-${i}`
      add(id, `s${id}`)
      upsertSubagent(id, { goal: 'goal', status: first, subagent_id: 'sub' })
    }

    for (let i = 0; i < 32; i += 1) {
      add(`f${round}-${i}`, `filler${round}-${i}`)
    }

    for (let i = 0; i < 32; i += 1) {
      upsertSubagent(`child${round}-${i}`, { goal: 'goal', status: 'completed', subagent_id: 'sub' })
    }

    for (let i = 0; i < 32; i += 1) {
      add(`more${round}-${i}`, `more-s${round}-${i}`)
    }

    counts.push(Object.keys($sessionStates.get()).filter(id => id.startsWith('child')).length)
  }

  expect(counts).toEqual([0, 0, 0])
})

// r4/r5: roster display policy (ambiguity, aliases, idle buckets) is not proof
// that work ended, so none of it may delete the running rows.
it.each(['ambiguous', 'newer-event', 'idle', 'reopen', 'alias-only', 'full-alias', 'different-runtime'])(
  'keeps running rows whatever the roster reports: %s (r4)',
  mode => {
    const { add, cache, evict, start } = mount()
    const alias = mode.includes('alias')

    if (alias) {
      $sessions.set([{ _lineage_root_id: S, id: 'tip', profile: 'default' }] as never)
    }

    const ids = mode === 'alias-only' ? ['tip'] : alias ? ['tip', S] : [S]
    setLiveWorkRosterRoutes(mode === 'ambiguous' ? { a: ids, b: ids } : { a: ids })
    start()
    reconcileBackgroundProcesses(R, [{ session_id: 'p1', status: 'running' }] as never)
    evict()
    expect(cache().sessionStateByRuntimeIdRef.current.has(R)).toBe(false)

    if (mode === 'reopen' || mode === 'different-runtime') {
      const id = mode === 'reopen' ? R : 'new'
      $activeSessionId.set(id)
      add(id, S)

      if (id !== R) {
        upsertSubagent(id, { goal: 'goal', status: 'running', subagent_id: 'sub2' })
      }
    }

    const at = Date.now() + (mode === 'newer-event' ? -1000 : 1000)
    setLiveWorkRosterSource('a', mode === 'ambiguous' ? [{ background: 1, session_id: S, subagents: 1 }] : [], at, ids)

    if (mode === 'ambiguous') {
      setLiveWorkRosterRoutes({ a: ids })
      $activeSessionId.set(R)
      add(R, S)
    }

    expect(state()?.storedSessionId).toBe(S)
    expect(childRows()?.[0]?.status).toBe('running')
    expect(processRows()?.[0]?.state).toBe('running')
  }
)

// r4/r5: retirement must not rescan retained runtimes on every store write.
it.each([
  [0, false],
  [8, false],
  [32, false],
  [96, false],
  [96, true]
])('makes no per-write membership checks with %i retained runtimes (covered roster: %s)', (n, covered) => {
  const { cache, evict, start, view } = mount()

  for (let i = 0; i < n; i += 1) {
    start(`run${i}`, `stored${i}`)
  }

  evict()

  if (covered) {
    const ids = Array.from({ length: n }, (_, i) => `stored${i}`)
    setLiveWorkRosterRoutes({ a: ids })
    setLiveWorkRosterSource(
      'a',
      ids.map(session_id => ({ session_id, subagents: 1 })),
      Date.now() + 1000,
      ids
    )
  }

  const stop = $sessionSubagentSummaryById.listen(() => {})
  expect(Object.keys($sessionStates.get()).filter(id => id.startsWith('run'))).toHaveLength(n)

  const map = cache().sessionStateByRuntimeIdRef.current
  const has = map.has
  let visits = 0
  map.has = function (key: string) {
    if (key.startsWith('run')) {
      visits += 1
    }

    return has.call(this, key)
  }

  for (let i = 0; i < 20; i += 1) {
    $sessionStates.set({
      ...$sessionStates.get(),
      stream: { busy: true, messages: [{ content: 'x'.repeat(i) }], storedSessionId: 'stream' } as never
    })
  }

  map.has = has
  stop()
  view.unmount()
  expect(visits).toBe(0)
})

// r5: another machine's idle read, a collapsed project or a disconnect
// changes which route claims the stored id. None of that ends B's work.
it.each(['disconnect', 'A-only', 'A-removed', 'project-stale', 'project-removed'])(
  'keeps rows when the claiming routes change: %s (r5)',
  async mode => {
    const { evict, start } = mount()
    $gatewayState.set('open')

    function Roster() {
      useLiveWorkRoster()

      return null
    }

    render(<Roster />)
    const a = gatewayRouteState('machine-A', 'default').key
    const b = gatewayRouteState('machine-B', 'default').key
    const rows = ['machine-A', 'machine-B'].map(connection_id => ({ connection_id, id: S, profile: 'default' }))
    const owner = { connectionId: 'machine-B', profile: 'default' }
    const project = mode.startsWith('project')

    if (project) {
      $sessions.set([rows[0]] as never)
      $portalProjectSessions.set({ [portalProjectCacheKey(owner, 'prj')]: { sessions: [rows[1]] } } as never)
    } else {
      $sessions.set(rows as never)
    }

    start()
    recordSessionEventScope({ connectionId: 'machine-B', profile: 'default', session_id: R })
    reconcileBackgroundProcesses(R, [{ session_id: 'p1', status: 'running' }] as never)
    evict()
    await new Promise(resolve => setTimeout(resolve, 5))
    const at = Date.now()
    setLiveWorkRosterSource(a, [], at, [S])
    setLiveWorkRosterSource(b, [{ background: 1, session_id: S, subagents: 1 }], at, [S])

    act(() => {
      if (mode === 'disconnect') {
        $gatewayState.set('idle')
      } else if (mode === 'project-stale') {
        markPortalProjectSessionsStale(owner, 'prj')
      } else if (mode === 'project-removed') {
        $sessions.set([])
      } else {
        $sessions.set([rows[mode === 'A-only' ? 0 : 1]] as never)
      }
    })

    expect(runtimeSessionOwner(R)).toMatchObject({ connectionId: 'machine-B' })
    expect(state()?.storedSessionId).toBe(S)
    expect(childRows()).toBeDefined()
    expect(processRows()).toBeDefined()
  }
)

// r6: unknown raw statuses are live; only the stores' terminal sets settle.
it.each(['child', 'process'])('treats an unknown raw %s status as live (r6)', kind => {
  const { add, evict } = mount()
  add(R, S)

  if (kind === 'child') {
    $subagentsBySession.set({ [R]: [{ id: 'x', status: 'pausing' } as never] })
  } else {
    $backgroundStatusBySession.set({ [R]: [{ id: 'x', state: 'pausing', type: 'background' } as never] })
  }

  evict()
  expect(state()).toBeDefined()
})

it.each([
  'queued',
  'running',
  'completed',
  'failed',
  'timeout',
  'error',
  'cancelled',
  'canceled',
  'interrupted',
  'unknown'
])('child wire status %s (r6)', status => {
  const { add, evict } = mount()
  add(R, S)
  upsertSubagent(R, { status, subagent_id: 'sub' })
  evict()
  expect(Boolean(state())).toBe(['queued', 'running', 'unknown'].includes(status))
})

it.each(['running', 'exited', 'killed', 'unknown'])('process wire status %s (r6)', status => {
  const { add, evict } = mount()
  add(R, S)
  reconcileBackgroundProcesses(R, [{ session_id: 'p', status }] as never)
  evict()
  expect(Boolean(state())).toBe(status !== 'exited')
})

// r6: a binding that changed after the eviction decision (cache reopen, a
// mirror-only session_key, new live work) is not the one being retired.
it.each(['cache', 'mirror', 'hold', 'live'])('after completion: %s (r6)', mode => {
  const { add, evict, start } = mount()
  start()
  evict()
  $activeSessionId.set(R)
  end()
  expect(state()).toBeDefined()

  if (mode === 'cache') {
    add(R, 'new')
  } else if (mode === 'mirror') {
    poll({ sessions: [{ id: R, session_key: 'new', status: 'idle' }] })
  } else if (mode === 'live') {
    reconcileBackgroundProcesses(R, [{ session_id: 'p', status: 'running' }] as never)
  }

  $activeSessionId.set(null)

  if (mode === 'hold' || mode === 'mirror') {
    evict()
  }

  expect(Boolean(state())).toBe(mode !== 'hold')

  if (mode !== 'hold') {
    expect(state()?.storedSessionId).toBe(mode === 'live' ? S : 'new')
  }
})

it('retires mixed work only after every row is terminal and the LRU evicts again (r6)', () => {
  const { evict, start } = mount()
  start()
  reconcileBackgroundProcesses(R, [{ session_id: 'p', status: 'running' }] as never)
  evict()
  end()
  expect(state()).toBeDefined()
  reconcileBackgroundProcesses(R, [{ exit_code: 1, session_id: 'p', status: 'exited' }] as never)
  expect(state()).toBeDefined()
  evict()
  expect(state()).toBeUndefined()
})

it('idle active_list polls do not rebuild cold rows (r6)', () => {
  const { add } = mount()
  const counts: number[][] = []
  const cold = () => Object.keys($sessionStates.get()).filter(id => id.startsWith('cold')).length

  for (let n = 0; n < 3; n += 1) {
    const sessions = []

    for (let i = 0; i < 32; i += 1) {
      const id = `cold${n}-${i}`
      add(id, id)
      sessions.push({ id, session_key: id, status: 'idle' as const })
    }

    for (let j = 0; j < 25; j += 1) {
      add(`x${n}-${j}`, `fill${j}`)
    }

    const before = cold()
    poll({ sessions })
    const after = cold()
    poll({ sessions: [] })
    counts.push([before, after, cold()])
  }

  expect(counts).toEqual([
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, 0]
  ])
})

// r6: a poll can prove a turn the cached snapshot has not seen yet; releasing
// the older transcript must not roll that projection back.
it.each([
  ['working', 'busy'],
  ['waiting', 'needsInput']
] as const)('keeps a %s turn proven by the poll across eviction (r6)', (status, flag) => {
  const { add, evict } = mount()
  add(R, S)
  poll({ sessions: [{ id: R, session_key: S, status }] })
  expect(state()?.[flag]).toBe(true)
  evict()
  expect(state()?.[flag]).toBe(true)
  expect(state()?.messages).toEqual([])
})

it('keeps a runtime whose completion event carried an unknown status (r6)', () => {
  const { evict, start } = mount()
  start()
  evict()
  upsertSubagent(R, { status: 'future', subagent_id: 'sub' }, true, 'subagent.complete')
  expect(state()).toBeDefined()
})

// r6: handoffs momentarily empty one store (fallback -> native child, child
// completion -> handed-off process). The work must stay under the stored id.
it.each(['native', 'handoff'])('keeps the stored-id projection through a %s handoff (r6)', mode => {
  const { add, evict, start } = mount()

  if (mode === 'native') {
    add(R, S)
    upsertSubagent(
      R,
      delegateTaskPayloads({ args: { goal: 'job' }, name: 'delegate_task', tool_id: 't' }, 'running', 'tool.start')[0]
    )
  } else {
    start()
  }

  recordSessionEventScope({ connectionId: 'B', profile: 'default', session_id: R })
  evict()
  expect(state()?.storedSessionId).toBe(S)

  handleToolEvent({
    deps: {
      nativeSubagentSessionsRef: { current: new Set(mode === 'native' ? [] : [R]) },
      sessionInterrupted: () => false
    },
    event: { type: mode === 'native' ? 'subagent.start' : 'subagent.complete' },
    payload: { goal: 'job', status: mode === 'native' ? 'running' : 'completed', subagent_id: 'sub' },
    sessionId: R
  } as never)

  if (mode === 'handoff') {
    reconcileBackgroundProcesses(R, [{ session_id: 'p', status: 'running' }] as never)
  }

  expect(
    mode === 'native' ? Object.keys($sessionSubagentSummaryById.get()) : $backgroundRunningSessionIds.get()
  ).toContain(S)
})
