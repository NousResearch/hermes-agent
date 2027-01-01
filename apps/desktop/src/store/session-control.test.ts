// @vitest-environment jsdom
import { JsonRpcGatewayError, requestTimedOutText } from '@hermes/shared'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const { refreshLegacyGoal } = vi.hoisted(() => ({ refreshLegacyGoal: vi.fn() }))

vi.mock('./goals', async importOriginal => ({
  ...(await importOriginal()),
  refreshSessionGoal: refreshLegacyGoal
}))

import { goalDisplayState } from '@/app/chat/composer/status-stack/goal-display-state'

import { $gateway } from './gateway'
import { isSessionGone, markSessionGone, resetBackgroundPollingGuard } from './runtime-gone'
import {
  $sessionControlBySession,
  applySessionControlSnapshot,
  applySessionControlUpdate,
  clearAllSessionControl,
  clearSessionControl,
  parseSessionControlSnapshot,
  refreshSessionControl,
  refreshSupportedSessionControlAfterTurn,
  runSessionControlAction,
  type SessionControlSnapshot,
  visibleControlError
} from './session-control'
import { resetBackgroundPollingGuardAfterRebind } from './session-gone-latch'

const FULL_SNAPSHOT: SessionControlSnapshot = {
  goal: {
    contract: {
      boundaries: 'desktop store only',
      constraints: 'do not lose state',
      outcome: 'session control is hydrated',
      stop_when: 'a human decision is required',
      verification: 'focused tests pass'
    },
    created_at: 1_700_000_000,
    gates: [{ attempts: 0, command: 'npm test', last_exit_code: null, max_retries: 2, timeout_seconds: 60 }],
    max_turns: 20,
    status: 'active',
    subgoals: ['write tests', 'repair state'],
    title: 'Repair session control',
    turns_used: 3,
    updated_at: 1_700_000_100,
    wait_barrier: { reason: 'waiting for deploy', type: 'until', until_at: 1_700_000_200 }
  },
  heartbeat: {
    created_at: 1_700_000_000,
    fire_count: 5,
    interval_seconds: 600,
    last_fired_at: 1_700_000_100,
    prompt: 'check health',
    status: 'active'
  },
  loop: {
    awaiting_response: false,
    created_at: 1_700_000_000,
    current_delay: 300,
    deferred_by_goal: false,
    interval_seconds: 300,
    last_fired_at: 1_700_000_100,
    max_ticks: 10,
    mode: 'interval',
    next_due_at: 1_700_000_400,
    prompt: 'check build status',
    status: 'active',
    ticks_fired: 3,
    times: 3,
    until: ''
  },
  revision: 'revision-1',
  updated_at: 1_700_000_100
}

function deferred<T>() {
  let resolve!: (value: T) => void
  let reject!: (error: unknown) => void

  const promise = new Promise<T>((resolvePromise, rejectPromise) => {
    resolve = resolvePromise
    reject = rejectPromise
  })

  return { promise, reject, resolve }
}

function useGateway(request: (method: string, params: Record<string, unknown>) => Promise<unknown>): void {
  $gateway.set({ request } as never)
}

describe('session-control store', () => {
  beforeEach(() => {
    refreshLegacyGoal.mockReset()
    clearAllSessionControl()
  })

  afterEach(() => {
    $gateway.set(null as never)
    resetBackgroundPollingGuard()
    clearAllSessionControl()
  })

  it('parses the exact persisted goal, loop, heartbeat, and wait-barrier shapes', () => {
    expect(parseSessionControlSnapshot(FULL_SNAPSHOT)).toEqual(FULL_SNAPSHOT)
  })

  it('parses a goal paused waiting on the user, as the backend sends it, into the waiting-on-you badge', () => {
    // `tui_gateway/methods_session_control.py::_safe_goal_snapshot`: a needs-user pause goes out as a
    // block (older parsers reject unknown verdicts); its state rides in paused_reason.
    const { wait_barrier: _barrier, ...goal } = FULL_SNAPSHOT.goal!

    const parsed = parseSessionControlSnapshot({
      ...FULL_SNAPSHOT,
      goal: {
        ...goal,
        last_reason: 'sign in over VNC',
        last_verdict: 'blocked',
        paused_reason: 'waiting on you: sign in over VNC',
        status: 'paused'
      }
    })

    expect(parsed?.goal).toBeTruthy()
    expect(goalDisplayState(parsed!.goal!)).toBe('needsYou')
  })

  it.each([
    ['unknown goal status', { ...FULL_SNAPSHOT, goal: { ...FULL_SNAPSHOT.goal!, status: 'waiting' } }],
    ['non-finite top-level timestamp', { ...FULL_SNAPSHOT, updated_at: Number.NaN }],
    ['malformed goal contract', { ...FULL_SNAPSHOT, goal: { ...FULL_SNAPSHOT.goal!, contract: { outcome: 3 } } }],
    [
      'gate output that is not in the allowlisted summary',
      {
        ...FULL_SNAPSHOT,
        goal: { ...FULL_SNAPSHOT.goal!, gates: [{ ...FULL_SNAPSHOT.goal!.gates[0], last_output_tail: 'leak' }] }
      }
    ],
    [
      'wait target that does not match its discriminator',
      { ...FULL_SNAPSHOT, goal: { ...FULL_SNAPSHOT.goal!, wait_barrier: { reason: 'pid', target: '7', type: 'pid' } } }
    ],
    ['unknown loop mode', { ...FULL_SNAPSHOT, loop: { ...FULL_SNAPSHOT.loop!, mode: 'fixed' } }],
    ['malformed heartbeat', { ...FULL_SNAPSHOT, heartbeat: { ...FULL_SNAPSHOT.heartbeat!, fire_count: 'five' } }],
    ['unknown top-level field', { ...FULL_SNAPSHOT, unsupported: true }]
  ])('rejects %s without accepting a partial snapshot', (_name, value) => {
    expect(parseSessionControlSnapshot(value)).toBeNull()
  })

  it('falls back once on the unsupported transition and suppresses future compatibility retries', async () => {
    const request = vi.fn(async () => {
      throw new JsonRpcGatewayError('method not found', { code: -32601 })
    })

    useGateway(request)

    await refreshSessionControl('s1')
    await refreshSessionControl('s1')

    expect($sessionControlBySession.get().s1).toMatchObject({
      capability: 'unsupported',
      loading: false,
      snapshot: null
    })
    expect(refreshLegacyGoal).toHaveBeenCalledTimes(1)
    expect(refreshLegacyGoal).toHaveBeenCalledWith('s1')
    expect(request).toHaveBeenCalledTimes(1)
  })

  it('retains the last good snapshot and reports a bounded ordinary read error', async () => {
    applySessionControlSnapshot('s1', FULL_SNAPSHOT)
    const message = 'x'.repeat(500)
    useGateway(
      vi.fn(async () => {
        throw new Error(message)
      })
    )

    await expect(refreshSessionControl('s1', { background: true })).resolves.toBeDefined()

    const entry = $sessionControlBySession.get().s1!
    expect(entry.snapshot!.revision).toBe(FULL_SNAPSHOT.revision)
    expect(entry.capability).toBe('supported')
    expect(entry.error).toHaveLength(240)
    expect(entry.loading).toBe(false)
  })

  it('retries a read that got no reply once, and reads again when the turn ends', async () => {
    const late = new Error(requestTimedOutText(30, 'session.control.read'))
    const request = vi.fn().mockRejectedValueOnce(late).mockResolvedValueOnce({ control: FULL_SNAPSHOT })
    useGateway(request)
    await refreshSessionControl('s1')
    expect($sessionControlBySession.get().s1).toMatchObject({ error: null, snapshot: { revision: 'revision-1' } })
    expect(request).toHaveBeenCalledTimes(2)

    // Never answered yet, so whether this chat supports the read is still unknown.
    clearAllSessionControl()
    request.mockReset().mockRejectedValue(late)
    await refreshSessionControl('s1')
    expect(request).toHaveBeenCalledTimes(2)
    const entry = $sessionControlBySession.get().s1!
    expect(entry).toMatchObject({ capability: 'unknown', loading: false })
    expect([visibleControlError(entry, true), visibleControlError(entry, false)]).toEqual([null, late.message])

    request.mockReset().mockResolvedValue({ control: FULL_SNAPSHOT })
    await refreshSupportedSessionControlAfterTurn('s1')
    expect($sessionControlBySession.get().s1).toMatchObject({ capability: 'supported', error: null })
  })

  it('does not retry a read for a chat that went away or was superseded while it waited', async () => {
    const first = deferred<unknown>()
    const request = vi.fn(() => first.promise)
    useGateway(request)
    const read = refreshSessionControl('s1')
    markSessionGone('s1')
    first.reject(new Error(requestTimedOutText(30, 'session.control.read')))
    await read
    expect(request).toHaveBeenCalledTimes(1)
  })

  it.each([
    ['gone verdict', new JsonRpcGatewayError('session not found', { code: 4001 })],
    ['disconnect', new Error('gateway disconnected')]
  ])('reads again when a %s answers a read sent before the session was rebound', async (_label, failure) => {
    const early = deferred<unknown>()
    const request = vi.fn().mockReturnValueOnce(early.promise).mockResolvedValue({ control: FULL_SNAPSHOT })
    useGateway(request)

    const reading = refreshSessionControl('s1')
    resetBackgroundPollingGuardAfterRebind('session.resume', { session_id: 's1' }, { session_id: 's1' })
    early.reject(failure)
    await reading

    expect(isSessionGone('s1')).toBe(false)
    expect(request).toHaveBeenCalledTimes(2)
    expect($sessionControlBySession.get().s1).toMatchObject({
      capability: 'supported',
      error: null,
      loading: false,
      snapshot: { revision: 'revision-1' }
    })
  })

  it('still believes a gone verdict for the current binding', async () => {
    const request = vi.fn().mockRejectedValue(new JsonRpcGatewayError('session not found', { code: 4001 }))
    useGateway(request)

    await refreshSessionControl('s1')

    expect(isSessionGone('s1')).toBe(true)
    expect(request).toHaveBeenCalledTimes(1)
  })

  it('downgrades a current action method-not-found once, preserves its snapshot, and still rejects', async () => {
    applySessionControlSnapshot('s1', FULL_SNAPSHOT)
    useGateway(
      vi.fn(async () => {
        throw new JsonRpcGatewayError('method not found', { code: -32601 })
      })
    )

    await expect(runSessionControlAction('s1', 'goal.pause')).rejects.toThrow('method not found')

    expect($sessionControlBySession.get().s1).toMatchObject({
      capability: 'unsupported',
      error: null,
      loading: false,
      pendingAction: null,
      snapshot: { revision: FULL_SNAPSHOT.revision }
    })
    expect(refreshLegacyGoal).toHaveBeenCalledTimes(1)
    expect(refreshLegacyGoal).toHaveBeenCalledWith('s1')
  })

  it('does not let a method-not-found action response downgrade a newer event snapshot', async () => {
    applySessionControlSnapshot('s1', FULL_SNAPSHOT)
    const response = deferred<unknown>()
    useGateway(vi.fn(() => response.promise))

    const action = runSessionControlAction('s1', 'goal.pause')
    applySessionControlUpdate('s1', { ...FULL_SNAPSHOT, revision: 'event-newer' })
    response.reject(new JsonRpcGatewayError('method not found', { code: -32601 }))

    await expect(action).rejects.toThrow('method not found')
    expect($sessionControlBySession.get().s1).toMatchObject({
      capability: 'supported',
      error: 'method not found',
      loading: false,
      pendingAction: null,
      snapshot: { revision: 'event-newer' }
    })
    expect(refreshLegacyGoal).not.toHaveBeenCalled()
  })

  it('does not let a stale method-not-found response disturb a newer action', async () => {
    applySessionControlSnapshot('s1', FULL_SNAPSHOT)
    const olderResponse = deferred<unknown>()
    const newerResponse = deferred<unknown>()
    useGateway(
      vi
        .fn()
        .mockImplementationOnce(() => olderResponse.promise)
        .mockImplementationOnce(() => newerResponse.promise)
    )

    const olderAction = runSessionControlAction('s1', 'goal.pause')
    const newerAction = runSessionControlAction('s1', 'goal.resume')
    olderResponse.reject(new JsonRpcGatewayError('method not found', { code: -32601 }))

    await expect(olderAction).rejects.toThrow('method not found')
    expect($sessionControlBySession.get().s1).toMatchObject({
      capability: 'supported',
      error: null,
      loading: true,
      pendingAction: 'goal.resume',
      snapshot: { revision: FULL_SNAPSHOT.revision }
    })
    expect(refreshLegacyGoal).not.toHaveBeenCalled()

    newerResponse.resolve({
      control: { ...FULL_SNAPSHOT, revision: 'newer-action' },
      dispatch: { display: null, message: null, notice: null, output: 'resumed', type: 'exec' }
    })
    await expect(newerAction).resolves.toMatchObject({ output: 'resumed' })
    expect($sessionControlBySession.get().s1).toMatchObject({
      loading: false,
      pendingAction: null,
      snapshot: { revision: 'newer-action' }
    })
  })

  it('submits only the requested action and exposes its pending state on that session', async () => {
    const response = deferred<unknown>()
    const request = vi.fn(() => response.promise)
    useGateway(request)

    const action = runSessionControlAction('s1', 'subgoal.add', { text: 'verify hydration' })
    expect($sessionControlBySession.get().s1).toMatchObject({
      capability: 'unknown',
      loading: true,
      pendingAction: 'subgoal.add'
    })
    expect($sessionControlBySession.get().s2).toBeUndefined()
    expect(request).toHaveBeenCalledWith('session.control', {
      action: 'subgoal.add',
      args: { text: 'verify hydration' },
      session_id: 's1'
    })

    response.resolve({
      control: { ...FULL_SNAPSHOT, revision: 'action-revision' },
      dispatch: { display: null, message: null, notice: null, output: 'added', type: 'exec' }
    })

    await expect(action).resolves.toEqual({ display: null, message: null, notice: null, output: 'added', type: 'exec' })
    expect($sessionControlBySession.get().s1).toMatchObject({
      capability: 'supported',
      error: null,
      pendingAction: null
    })
  })

  it('rejects a failed action truthfully while retaining the good snapshot and clearing its pending state', async () => {
    applySessionControlSnapshot('s1', FULL_SNAPSHOT)
    useGateway(
      vi.fn(async () => {
        throw new Error('backend unavailable')
      })
    )

    await expect(runSessionControlAction('s1', 'goal.pause')).rejects.toThrow('backend unavailable')

    expect($sessionControlBySession.get().s1).toMatchObject({ error: 'backend unavailable', pendingAction: null })
    expect($sessionControlBySession.get().s1!.snapshot!.revision).toBe(FULL_SNAPSHOT.revision)
  })

  it('reports a refused action by the reason the gateway gave, not its code', async () => {
    applySessionControlSnapshot('s1', FULL_SNAPSHOT)
    const detail = 'No active goal. Set one with /goal <text>.'
    useGateway(
      vi.fn(async () => {
        throw new JsonRpcGatewayError('goal_not_active', { code: 4001, data: { detail, reason: 'goal_not_active' } })
      })
    )

    await expect(runSessionControlAction('s1', 'subgoal.add', { text: 'cite the changelog' })).rejects.toThrow(detail)

    expect($sessionControlBySession.get().s1).toMatchObject({ error: detail, pendingAction: null })
  })

  it('keeps a pending action current through an event and publishes its later failure', async () => {
    applySessionControlSnapshot('s1', FULL_SNAPSHOT)
    const response = deferred<unknown>()
    useGateway(vi.fn(() => response.promise))

    const action = runSessionControlAction('s1', 'goal.pause')
    expect($sessionControlBySession.get().s1).toMatchObject({ loading: true, pendingAction: 'goal.pause' })

    applySessionControlUpdate('s1', { ...FULL_SNAPSHOT, revision: 'event-newer' })
    expect($sessionControlBySession.get().s1).toMatchObject({
      error: null,
      loading: true,
      pendingAction: 'goal.pause',
      snapshot: { revision: 'event-newer' }
    })

    response.reject(new Error('backend unavailable'))
    await expect(action).rejects.toThrow('backend unavailable')

    expect($sessionControlBySession.get().s1).toMatchObject({
      error: 'backend unavailable',
      loading: false,
      pendingAction: null,
      snapshot: { revision: 'event-newer' }
    })
  })

  it('does not let a late read overwrite a newer event', async () => {
    const slow = deferred<unknown>()
    useGateway(vi.fn(() => slow.promise))

    const read = refreshSessionControl('s1')
    expect($sessionControlBySession.get().s1).toMatchObject({ loading: true, pendingAction: null })

    applySessionControlUpdate('s1', { ...FULL_SNAPSHOT, revision: 'event-newer' })
    expect($sessionControlBySession.get().s1).toMatchObject({
      loading: false,
      pendingAction: null,
      snapshot: { revision: 'event-newer' }
    })

    slow.resolve({ control: { ...FULL_SNAPSHOT, revision: 'read-stale' } })
    await read

    expect($sessionControlBySession.get().s1).toMatchObject({
      loading: false,
      pendingAction: null,
      snapshot: { revision: 'event-newer' }
    })
  })

  it('does not let a late read overwrite a newer action response', async () => {
    const slow = deferred<unknown>()

    const request = vi
      .fn()
      .mockImplementationOnce(() => slow.promise)
      .mockResolvedValueOnce({
        control: { ...FULL_SNAPSHOT, revision: 'action-newer' },
        dispatch: { display: null, message: null, notice: null, output: 'paused', type: 'exec' }
      })

    useGateway(request)

    const read = refreshSessionControl('s1')
    await runSessionControlAction('s1', 'goal.pause')
    slow.resolve({ control: { ...FULL_SNAPSHOT, revision: 'read-stale' } })
    await read

    expect($sessionControlBySession.get().s1!.snapshot!.revision).toBe('action-newer')
  })

  it('a gateway-switch wipe drops every entry and strands in-flight responses from the old backend', async () => {
    applySessionControlSnapshot('supported', FULL_SNAPSHOT)
    const slowRead = deferred<unknown>()
    const slowAction = deferred<unknown>()
    useGateway(vi.fn((method: string) => (method === 'session.control' ? slowAction.promise : slowRead.promise)))

    const read = refreshSessionControl('probing')
    const action = runSessionControlAction('supported', 'goal.pause')

    clearAllSessionControl()
    expect($sessionControlBySession.get()).toEqual({})

    slowRead.resolve({ control: FULL_SNAPSHOT })
    slowAction.resolve({
      control: { ...FULL_SNAPSHOT, revision: 'stale-action' },
      dispatch: { display: null, message: null, notice: null, output: 'paused', type: 'exec' }
    })
    await read
    await action

    expect($sessionControlBySession.get()).toEqual({})
  })

  it('does not let a late read repopulate a cleared session', async () => {
    const slow = deferred<unknown>()
    useGateway(vi.fn(() => slow.promise))

    const read = refreshSessionControl('s1')
    clearSessionControl('s1')
    slow.resolve({ control: FULL_SNAPSHOT })
    await read

    expect($sessionControlBySession.get().s1).toBeUndefined()
  })

  it('does not let an older read overwrite a newer read', async () => {
    const slow = deferred<unknown>()
    const fast = deferred<unknown>()

    const request = vi
      .fn()
      .mockImplementationOnce(() => slow.promise)
      .mockImplementationOnce(() => fast.promise)

    useGateway(request)

    const older = refreshSessionControl('s1')
    const newer = refreshSessionControl('s1')
    fast.resolve({ control: { ...FULL_SNAPSHOT, revision: 'newer-read' } })
    await newer
    slow.resolve({ control: { ...FULL_SNAPSHOT, revision: 'older-read' } })
    await older

    expect($sessionControlBySession.get().s1!.snapshot!.revision).toBe('newer-read')
  })

  it('applies an authoritative action response after an intermediate event', async () => {
    const slow = deferred<unknown>()
    useGateway(vi.fn(() => slow.promise))

    const action = runSessionControlAction('s1', 'goal.pause')
    expect($sessionControlBySession.get().s1).toMatchObject({ loading: true, pendingAction: 'goal.pause' })

    applySessionControlUpdate('s1', { ...FULL_SNAPSHOT, revision: 'event-newer' })
    expect($sessionControlBySession.get().s1).toMatchObject({
      loading: true,
      pendingAction: 'goal.pause',
      snapshot: { revision: 'event-newer' }
    })

    slow.resolve({
      control: { ...FULL_SNAPSHOT, revision: 'action-stale' },
      dispatch: { display: null, message: null, notice: null, output: 'paused', type: 'exec' }
    })

    await expect(action).resolves.toMatchObject({ output: 'paused', type: 'exec' })
    expect($sessionControlBySession.get().s1).toMatchObject({
      loading: false,
      pendingAction: null,
      snapshot: { revision: 'action-stale' }
    })
  })
})
