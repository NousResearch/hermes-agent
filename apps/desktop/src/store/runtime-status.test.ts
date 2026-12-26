import { afterEach, beforeEach, describe, expect, it } from 'vitest'

import type { ClientSessionState } from '@/app/types'
import type { SessionInfo } from '@/hermes'
import { createClientSessionState } from '@/lib/chat-runtime'
import { makeSessionInfo } from '@/test/session-info'

import { resetSidebarView, setSidebarOrdering } from './layout'
import { $profileDotStateByScope, profileDotScopeKey } from './profile-dot-state'
import { $sessions, $unreadFinishedSessionIds } from './session'
import { setSessionsWaitingOnCard } from './session-card-wait'
import {
  $attentionSessionIds,
  $draftSessionIds,
  $sessionStates,
  $workingSessionIds,
  clearAllSessionStates,
  recordSessionEventScope
} from './session-states'
import { $unreadFinishedMarkers } from './session-unread'
import { $sidebarSessionRankIds } from './sidebar-sort'

const state = (storedId: null | string, over: Partial<ClientSessionState> = {}): ClientSessionState => ({
  ...createClientSessionState(storedId),
  ...over
})

const delta = (runtimeId: string, text: string) => {
  const states = $sessionStates.get()
  $sessionStates.set({
    ...states,
    [runtimeId]: {
      ...states[runtimeId]!,
      messages: [{ id: 'm', parts: [{ text, type: 'text' }], role: 'assistant' }] as never
    }
  })
}

const stops: (() => void)[] = []

function reset() {
  stops.splice(0).forEach(stop => stop())
  clearAllSessionStates()
  setSessionsWaitingOnCard([])
  $sessions.set([])
  $unreadFinishedMarkers.set({})
  $unreadFinishedSessionIds.set([])
  resetSidebarView()
}

beforeEach(reset)
afterEach(reset)

/** How often the row list is walked: every recompute of a status view reads it. */
function countedRows(rows: SessionInfo[]) {
  const counter = { reads: 0 }

  const proxy = new Proxy(rows, {
    get(target, key, receiver) {
      if (key === Symbol.iterator || key === 'filter' || key === 'find' || key === 'some') {
        counter.reads += 1
      }

      return Reflect.get(target, key, receiver)
    }
  })

  return { counter, rows: proxy }
}

describe('streamed tokens', () => {
  it('recompute no status view and notify no subscriber', () => {
    const { counter, rows } = countedRows([makeSessionInfo({ id: 's1' }), makeSessionInfo({ id: 's2' })])
    $sessions.set(rows)
    $sessionStates.set({ r1: state('s1', { busy: true }), r2: state('s2') })
    delta('r1', 'first')
    let emits = 0

    for (const store of [$workingSessionIds, $attentionSessionIds, $draftSessionIds, $profileDotStateByScope]) {
      stops.push(store.listen(() => (emits += 1)))
      store.get()
    }

    counter.reads = 0

    for (let i = 0; i < 20; i += 1) {
      delta('r1', `token ${i}`)
    }

    expect({ emits, reads: counter.reads }).toEqual({ emits: 0, reads: 0 })
  })
})

describe('status edges still show at once', () => {
  it('follows busy, a prompt, a parked card, a rebind, the first message and a dropped runtime', () => {
    $sessions.set([])
    stops.push(
      $workingSessionIds.listen(() => {}),
      $attentionSessionIds.listen(() => {}),
      $draftSessionIds.listen(() => {})
    )
    const patch = (over: Partial<ClientSessionState>) =>
      $sessionStates.set({ ...$sessionStates.get(), r1: { ...$sessionStates.get().r1!, ...over } })

    $sessionStates.set({ r1: state('s1') })
    expect($draftSessionIds.get()).toEqual(['s1'])
    patch({ busy: true })
    expect([$workingSessionIds.get(), $draftSessionIds.get()]).toEqual([['s1'], []])
    patch({ needsInput: true })
    expect($attentionSessionIds.get()).toEqual(['s1'])
    patch({ busy: false, needsInput: false })
    expect([$workingSessionIds.get(), $attentionSessionIds.get(), $draftSessionIds.get()]).toEqual([[], [], ['s1']])
    setSessionsWaitingOnCard(['r1'])
    expect($attentionSessionIds.get()).toEqual(['s1'])
    patch({ storedSessionId: 's2' })
    expect($attentionSessionIds.get()).toEqual(['s2'])
    setSessionsWaitingOnCard([])
    expect($attentionSessionIds.get()).toEqual([])
    delta('r1', 'hello')
    expect($draftSessionIds.get()).toEqual([])
    patch({ busy: true })
    $sessionStates.set({})
    expect($workingSessionIds.get()).toEqual([])
  })

  it('lights a profile once its socket is proven, moves it with a new owner, and clears it on drop', () => {
    const seen = (connectionId: string) =>
      $profileDotStateByScope.get()[profileDotScopeKey(connectionId, 'writer')]?.state
    stops.push($profileDotStateByScope.listen(() => {}))
    $sessionStates.set({ r1: state('hidden', { busy: true }) })
    expect($profileDotStateByScope.get()).toEqual({})

    recordSessionEventScope({ connectionId: 'm1', profile: 'writer', session_id: 'r1' })
    expect(seen('m1')).toBe('working')

    recordSessionEventScope({ connectionId: 'm2', profile: 'writer', session_id: 'r1' })
    expect([seen('m1'), seen('m2')]).toEqual([undefined, 'working'])

    setSessionsWaitingOnCard(['r1'])
    expect(seen('m2')).toBe('needs-input')

    clearAllSessionStates()
    setSessionsWaitingOnCard([])
    expect($profileDotStateByScope.get()).toEqual({})
  })
})

it('every view equals a scan of the full states through random edits', () => {
  let seed = 7
  const random = (n: number) => (seed = (seed * 1103515245 + 12345) & 0x7fffffff) % n
  // An id can be any string, including one a plain object would lose.
  const runtimes = ['r0', 'r1', 'r2', 'r3', 'r4', '__proto__']
  let parked: string[] = []

  for (const store of [$workingSessionIds, $attentionSessionIds, $draftSessionIds, $profileDotStateByScope]) {
    stops.push(store.listen(() => {}))
  }

  for (let round = 0; round < 1500; round += 1) {
    const id = runtimes[random(runtimes.length)]!
    const states = $sessionStates.get()
    const held = Object.hasOwn(states, id) ? states[id]! : state(`s${id}`)
    const action = random(9)

    if (action === 0) {
      const { [id]: _dropped, ...rest } = states
      $sessionStates.set(rest)
    } else if (action === 1) {
      parked = runtimes.filter(() => random(3) === 0)
      setSessionsWaitingOnCard(parked)
    } else if (action === 2) {
      recordSessionEventScope({ connectionId: `m${random(2)}`, profile: ['a', 'b'][random(2)], session_id: id })
    } else {
      const over: Partial<ClientSessionState> =
        action === 3
          ? { busy: !held.busy }
          : action === 4
            ? { needsInput: !held.needsInput }
            : action === 5
              ? { messages: [] }
              : action === 6
                ? { storedSessionId: [null, `s${id}`, `t${id}`][random(3)] }
                : { messages: [{ id: String(round) }] as never }
      $sessionStates.set({ ...states, [id]: { ...held, ...over } })
    }

    const now = Object.entries($sessionStates.get())
    const idsWhere = (pred: (s: ClientSessionState, runtimeId: string) => boolean) =>
      [...new Set(now.filter(([id, s]) => pred(s, id)).map(([id, s]) => s.storedSessionId ?? id))].sort()
    const waits = (s: ClientSessionState, runtimeId: string) => s.needsInput || parked.includes(runtimeId)

    expect([...$workingSessionIds.get()].sort()).toEqual(idsWhere(s => s.busy))
    expect([...$attentionSessionIds.get()].sort()).toEqual(idsWhere(waits))
    expect([...$draftSessionIds.get()].sort()).toEqual(idsWhere(s => !s.busy && s.messages.length === 0))
  }
})

describe('$sidebarSessionRankIds', () => {
  const rows = [
    makeSessionInfo({ id: 'a', input_tokens: 5, message_count: 1, started_at: 1 }),
    makeSessionInfo({ id: 'b', input_tokens: 9, message_count: 1, started_at: 2 })
  ]

  it('keeps its array while the order stands, and follows it when it moves', () => {
    $sessions.set(rows)
    setSidebarOrdering('tokens')
    let emits = 0
    stops.push($sidebarSessionRankIds.listen(() => (emits += 1)))
    const first = $sidebarSessionRankIds.get()
    expect(first).toEqual(['b', 'a'])

    // A status change and a refreshed list in the same order repaint nothing.
    $sessionStates.set({ r1: state('a', { busy: true }) })
    $sessions.set(rows.map(row => ({ ...row, title: 'renamed' })))
    expect($sidebarSessionRankIds.get()).toBe(first)
    expect(emits).toBe(0)

    $sessions.set([{ ...rows[0]!, input_tokens: 50 }, rows[1]!])
    expect($sidebarSessionRankIds.get()).toEqual(['a', 'b'])
    setSidebarOrdering('created')
    expect($sidebarSessionRankIds.get()).toEqual(['b', 'a'])
  })

  it('the status order still follows every status change', () => {
    $sessions.set(rows)
    setSidebarOrdering('status')
    stops.push($sidebarSessionRankIds.listen(() => {}))
    $sessionStates.set({ r2: state('b', { busy: true }) })
    expect($sidebarSessionRankIds.get()).toEqual(['b', 'a'])
    $sessionStates.set({ r1: state('a', { busy: true, needsInput: true }), r2: state('b', { busy: true }) })
    expect($sidebarSessionRankIds.get()).toEqual(['a', 'b'])
  })
})
