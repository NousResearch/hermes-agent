import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { createClientSessionState } from '@/lib/chat-runtime'

import { $liveWorkRoster, $liveWorkRosterRoutes, setLiveWorkRosterSource } from './live-work-roster'
import { applySessionControlSnapshot, applySessionControlUpdate, clearAllSessionControl, clearSessionControl } from './session-control'
import { $loopingSessionIds } from './session-loops'
import { clearAllSessionStates, publishSessionState } from './session-states'

const loop = (status: 'active' | 'done') => ({
  awaiting_response: false,
  created_at: 1,
  current_delay: 0,
  deferred_by_goal: false,
  interval_seconds: 7200,
  last_fired_at: 1,
  max_ticks: 100,
  mode: 'interval',
  next_due_at: 2,
  prompt: 'check the PR',
  status,
  ticks_fired: 1,
  times: 0,
  until: ''
})

const control = (status: 'active' | 'done') => ({
  goal: null,
  heartbeat: null,
  loop: loop(status),
  revision: status,
  updated_at: 1
})

const reset = () => {
  clearAllSessionControl()
  clearAllSessionStates()
  $liveWorkRoster.set({})
  $liveWorkRosterRoutes.set({})
}

describe('$loopingSessionIds', () => {
  beforeEach(() => {
    vi.useFakeTimers()
    reset()
  })

  afterEach(() => {
    reset()
    vi.useRealTimers()
  })

  it('takes the newer of the roster read and the open chat’s own event, both ways', () => {
    const roster = (at: number, looping: boolean) =>
      setLiveWorkRosterSource('src', looping ? [{ loop: true, session_id: 'chat' }] : [], at, ['chat'])

    roster(100, true)
    expect($loopingSessionIds.get()).toEqual(['chat'])

    // Stopped from its card: the roster read before that must not keep it lit.
    publishSessionState('rt', createClientSessionState('chat'))
    vi.setSystemTime(200)
    applySessionControlUpdate('rt', control('done'))
    expect($loopingSessionIds.get()).toEqual([])

    vi.setSystemTime(300)
    applySessionControlUpdate('rt', control('active'))
    expect($loopingSessionIds.get()).toEqual(['chat'])

    // The pane closed and heard nothing more; a later read says the loop ended.
    roster(400, false)
    expect($loopingSessionIds.get()).toEqual([])
  })

  it('never starts from a read, and an unchanged empty roster still ends it', () => {
    const emptyRoster = (at: number) => setLiveWorkRosterSource('src', [], at, ['chat'])

    emptyRoster(100)
    publishSessionState('rt', createClientSessionState('chat'))

    // Opening a chat whose classic CLI quit: its dormant loop is still saved as active.
    vi.setSystemTime(200)
    applySessionControlSnapshot('rt', control('active'))
    expect($loopingSessionIds.get()).toEqual([])

    applySessionControlUpdate('rt', control('active'))
    expect($loopingSessionIds.get()).toEqual(['chat'])
    // An older gateway's roster never mentions loops, so its silence ends nothing.
    setLiveWorkRosterSource('src', [], 250, ['chat'], true)
    expect($loopingSessionIds.get()).toEqual(['chat'])
    emptyRoster(300)
    expect($loopingSessionIds.get()).toEqual([])
  })

  it('stays off when the chat closes right after its loop was stopped', () => {
    setLiveWorkRosterSource('src', [{ loop: true, session_id: 'chat' }], 100, ['chat'])
    publishSessionState('rt', createClientSessionState('chat'))
    vi.setSystemTime(200)
    applySessionControlUpdate('rt', control('done'))

    clearSessionControl('rt')
    clearAllSessionStates()
    expect($loopingSessionIds.get()).toEqual([])
  })
})
