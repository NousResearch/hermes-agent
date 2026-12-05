// @vitest-environment jsdom
import { JsonRpcGatewayError } from '@hermes/shared'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import {
  $backgroundStatusBySession,
  dismissBackgroundProcess,
  isSessionGoneForBackgroundPolling,
  reconcileBackgroundProcesses,
  refreshBackgroundProcesses,
  resetBackgroundPollingGuard,
  resetSessionBackground,
  stopBackgroundProcess
} from './composer-status'
import { $gateway } from './gateway'
import { markSessionGone } from './runtime-gone'
import { resetBackgroundPollingGuardAfterRebind } from './session-gone-latch'

vi.mock('./notifications', () => ({ notifyError: vi.fn() }))
import { notifyError } from './notifications'

vi.mock('./native-notifications', () => ({ dispatchNativeNotification: vi.fn() }))
import { dispatchNativeNotification } from './native-notifications'

const SID = 'sess-1'

const running = (id: string, command = `cmd ${id}`) => ({ command, session_id: id, status: 'running' })

const exited = (id: string, exit_code = 0, command = `cmd ${id}`) => ({
  command,
  exit_code,
  session_id: id,
  status: 'exited'
})

// process.list rows for a finished process carry the registry's explicit
// completion_reason (tools/process_registry.py::list_sessions).
const finished = (id: string, exit_code: number, completion_reason: string) => ({
  command: `cmd ${id}`,
  completion_reason,
  exit_code,
  session_id: id,
  status: 'exited'
})

const items = () => $backgroundStatusBySession.get()[SID] ?? []

describe('reconcileBackgroundProcesses', () => {
  beforeEach(() => {
    // Fake timers so the success self-clear (a real setTimeout) is deterministic
    // and never leaks a pending timer between tests.
    vi.useFakeTimers()
    reconcileBackgroundProcesses(SID, [])
    resetBackgroundPollingGuard()
    $backgroundStatusBySession.set({})
    vi.clearAllMocks()
  })

  afterEach(() => {
    vi.clearAllTimers()
    vi.useRealTimers()
  })

  it('maps registry entries to status items', () => {
    reconcileBackgroundProcesses(SID, [running('a'), exited('b', 0), exited('c', 1)])

    expect(items().map(i => [i.id, i.state])).toEqual([
      ['a', 'running'],
      ['b', 'done'],
      ['c', 'failed']
    ])
    expect(items()[2]!.exitCode).toBe(1)
  })

  it('renders a confirmed kill as stopped, not failed', () => {
    // kill_process records exit -15 with completion_reason "killed".
    reconcileBackgroundProcesses(SID, [finished('k1', -15, 'killed')])

    expect(items().map(i => [i.id, i.state, i.exitCode])).toEqual([['k1', 'stopped', -15]])
  })

  it('keeps backend loss failed even though its exit code is negative', () => {
    // Environment disappeared: exit -1, completion_reason "lost".
    reconcileBackgroundProcesses(SID, [finished('l1', -1, 'lost')])

    expect(items().map(i => [i.id, i.state, i.exitCode])).toEqual([['l1', 'failed', -1]])
  })

  it('keeps a negative signal exit failed unless the registry says it was killed', () => {
    // e.g. a crash surfacing as a negative returncode (SIGSEGV) is a failure.
    reconcileBackgroundProcesses(SID, [finished('s', -11, 'exited'), exited('n', -15)])

    expect(items().map(i => [i.id, i.state])).toEqual([
      ['s', 'failed'],
      ['n', 'failed']
    ])
  })

  it('notifies for a natural exit or backend loss, but not for a deliberate kill', () => {
    vi.mocked(dispatchNativeNotification).mockClear()
    reconcileBackgroundProcesses(SID, [running('k2'), running('l2')])
    reconcileBackgroundProcesses(SID, [finished('k2', -15, 'killed'), finished('l2', -1, 'lost')])

    const notified = vi.mocked(dispatchNativeNotification).mock.calls.map(([payload]) => payload.body)

    expect(notified).toEqual(['cmd l2 (exit -1)'])
  })

  it('self-clears a stopped row on the short (success) linger', () => {
    reconcileBackgroundProcesses(SID, [finished('k3', -15, 'killed')])

    vi.advanceTimersByTime(5_000)

    expect(items()).toEqual([])
  })

  it('keeps row order stable when a process flips state or the snapshot reorders', () => {
    reconcileBackgroundProcesses(SID, [running('a'), running('b')])
    // Snapshot arrives reordered AND `a` has exited — rows must not move.
    reconcileBackgroundProcesses(SID, [running('b'), exited('a', 0)])

    expect(items().map(i => [i.id, i.state])).toEqual([
      ['a', 'done'],
      ['b', 'running']
    ])
  })

  it('appends new processes after existing rows', () => {
    reconcileBackgroundProcesses(SID, [running('a')])
    reconcileBackgroundProcesses(SID, [running('b'), running('a')])

    expect(items().map(i => i.id)).toEqual(['a', 'b'])
  })

  it('never resurrects a dismissed process while the registry still reports it', () => {
    reconcileBackgroundProcesses(SID, [exited('a', 0), running('b')])
    dismissBackgroundProcess(SID, 'a')

    reconcileBackgroundProcesses(SID, [exited('a', 0), running('b')])

    expect(items().map(i => i.id)).toEqual(['b'])
  })

  it('forgets a dismissal once the registry prunes the process', () => {
    reconcileBackgroundProcesses(SID, [exited('a', 0)])
    dismissBackgroundProcess(SID, 'a')

    // Registry pruned it…
    reconcileBackgroundProcesses(SID, [])
    // …so a future process reusing the id (new spawn) shows again.
    reconcileBackgroundProcesses(SID, [running('a')])

    expect(items().map(i => i.id)).toEqual(['a'])
  })

  it('drops the session key entirely when the last row goes away', () => {
    reconcileBackgroundProcesses(SID, [running('a')])
    reconcileBackgroundProcesses(SID, [])

    expect($backgroundStatusBySession.get()).toEqual({})
  })

  // The self-clear path calls dismissBackgroundProcess, which records the id in
  // the module-level dismissed set; use a fresh session per test so that record
  // can't bleed into another test's reconcile.
  const itemsOf = (sid: string) => $backgroundStatusBySession.get()[sid] ?? []

  it('self-clears a finished success after a short linger', () => {
    reconcileBackgroundProcesses('sess-clear', [exited('a', 0)])
    expect(itemsOf('sess-clear').map(i => i.id)).toEqual(['a'])

    vi.advanceTimersByTime(5_000)

    expect(itemsOf('sess-clear')).toEqual([])
  })

  it('self-clears a failed task too, but only after a longer linger', () => {
    reconcileBackgroundProcesses('sess-fail', [exited('a', 1)])

    // Still visible after the success window — the failure gets a longer one so
    // its exit code stays readable.
    vi.advanceTimersByTime(5_000)
    expect(itemsOf('sess-fail').map(i => [i.id, i.state])).toEqual([['a', 'failed']])

    vi.advanceTimersByTime(10_000)
    expect(itemsOf('sess-fail')).toEqual([])
  })

  it('never self-clears a still-running task', () => {
    reconcileBackgroundProcesses('sess-run', [running('a')])

    vi.advanceTimersByTime(60_000)

    expect(itemsOf('sess-run').map(i => i.id)).toEqual(['a'])
  })

  it('arms the self-clear only once a task finishes', () => {
    reconcileBackgroundProcesses('sess-arm', [running('a')])
    vi.advanceTimersByTime(60_000)
    // Still running after a minute — nothing scheduled yet.
    expect(itemsOf('sess-arm').map(i => i.id)).toEqual(['a'])

    reconcileBackgroundProcesses('sess-arm', [exited('a', 0)])
    vi.advanceTimersByTime(5_000)

    expect(itemsOf('sess-arm')).toEqual([])
  })

  it('dispatches rich backgroundDone notification: title + exit code + output tail', () => {
    // Start with running, then transition to exited with output
    reconcileBackgroundProcesses('sess-notify', [running('build-task', 'npm run build\nsome comment')])
    vi.clearAllMocks()

    const completedProc = {
      command: 'npm run build\nsome comment',
      exit_code: 0,
      output_tail: 'Building...\nCompilation successful\nOutput written to dist/',
      session_id: 'build-task',
      status: 'exited'
    }

    reconcileBackgroundProcesses('sess-notify', [completedProc])

    expect(dispatchNativeNotification).toHaveBeenCalledWith(
      expect.objectContaining({
        body: 'npm run build (exit 0)\nBuilding...\nCompilation successful\nOutput written to dist/',
        kind: 'backgroundDone'
      })
    )
  })

  it('omits exit code from notification body when undefined', () => {
    reconcileBackgroundProcesses('sess-no-exit', [running('task-x')])
    vi.clearAllMocks()

    reconcileBackgroundProcesses('sess-no-exit', [
      {
        command: 'task-x',
        output_tail: 'line1\nline2\nline3',
        session_id: 'task-x',
        status: 'exited'
      }
    ])

    expect(dispatchNativeNotification).toHaveBeenCalledWith(
      expect.objectContaining({
        body: 'task-x\nline1\nline2\nline3'
      })
    )
  })

  it('handles notification body when output is empty', () => {
    reconcileBackgroundProcesses('sess-empty', [running('quick-cmd')])
    vi.clearAllMocks()

    reconcileBackgroundProcesses('sess-empty', [
      {
        command: 'quick-cmd',
        exit_code: 1,
        session_id: 'quick-cmd',
        status: 'exited'
      }
    ])

    expect(dispatchNativeNotification).toHaveBeenCalledWith(
      expect.objectContaining({
        body: 'quick-cmd (exit 1)'
      })
    )
  })
})

// ── Dead-session polling guard (#94219 fallout) ──────────────────────────────
// The status stack polls `process.list` every 5s while a background row is on
// screen. `process.list` is session-scoped: against a runtime id the gateway no
// longer holds it returns 4001 "session not found". That failure was swallowed
// as "transient socket loss", so the poll re-sent the SAME dead id every 5s for
// the life of the window — 18,614 rejections against a single runtime id in one
// day on a real machine, and the log line the user reads as "session not found".
//
// A gone session is terminal, not transient: stop polling it.
describe('refreshBackgroundProcesses dead-session guard', () => {
  beforeEach(() => {
    $backgroundStatusBySession.set({})
    resetBackgroundPollingGuard()
  })

  afterEach(() => {
    $gateway.set(null as never)
    resetBackgroundPollingGuard()
  })

  it('classifies a 4001 session-not-found as gone, and a timeout as transient', () => {
    expect(isSessionGoneForBackgroundPolling(new Error('session not found'))).toBe(true)
    expect(isSessionGoneForBackgroundPolling(new Error('4001 session not found'))).toBe(true)
    expect(isSessionGoneForBackgroundPolling(new Error('Session Not Found'))).toBe(true)

    // Transient failures must NOT latch the guard — the session may still be alive.
    expect(isSessionGoneForBackgroundPolling(new Error('request timed out after 30s: process.list'))).toBe(false)
    expect(isSessionGoneForBackgroundPolling(new Error('not connected'))).toBe(false)
  })

  it('stops re-polling a session after the gateway reports it gone', async () => {
    const request = vi.fn(async () => {
      throw new Error('session not found')
    })

    $gateway.set({ request } as never)

    // First poll discovers the session is gone.
    await refreshBackgroundProcesses(SID)
    expect(request).toHaveBeenCalledTimes(1)

    // Every subsequent tick must be suppressed. Before the fix these all went
    // to the wire and each produced another gateway-side 4001.
    await refreshBackgroundProcesses(SID)
    await refreshBackgroundProcesses(SID)
    await refreshBackgroundProcesses(SID)

    expect(request).toHaveBeenCalledTimes(1)
  })

  it('keeps polling after a transient failure', async () => {
    const request = vi.fn(async () => {
      throw new Error('request timed out after 30s: process.list')
    })

    $gateway.set({ request } as never)

    await refreshBackgroundProcesses(SID)
    await refreshBackgroundProcesses(SID)

    // A timeout is not proof of death — the poll must retry.
    expect(request).toHaveBeenCalledTimes(2)
  })

  it('does not suppress a different, healthy session', async () => {
    const request = vi.fn(async (_method: string, params?: Record<string, unknown>) => {
      if (params?.session_id === SID) {
        throw new Error('session not found')
      }

      return { processes: [] }
    })

    $gateway.set({ request } as never)

    await refreshBackgroundProcesses(SID)
    await refreshBackgroundProcesses(SID)
    await refreshBackgroundProcesses('sess-healthy')
    await refreshBackgroundProcesses('sess-healthy')

    const targets = request.mock.calls.map(c => (c[1] as { session_id?: string } | undefined)?.session_id)
    expect(targets.filter(t => t === SID)).toHaveLength(1)
    expect(targets.filter(t => t === 'sess-healthy')).toHaveLength(2)
  })

  it('resumes polling a session that comes back (guard cleared on rebind)', async () => {
    const request = vi.fn(async () => {
      throw new Error('session not found')
    })

    $gateway.set({ request } as never)

    await refreshBackgroundProcesses(SID)
    await refreshBackgroundProcesses(SID)
    expect(request).toHaveBeenCalledTimes(1)

    // A fresh runtime bound to this session id clears the guard.
    resetBackgroundPollingGuard(SID)
    await refreshBackgroundProcesses(SID)

    expect(request).toHaveBeenCalledTimes(2)
  })

  it('dismisses a stale process row when Stop is clicked after the runtime is gone', async () => {
    reconcileBackgroundProcesses(SID, [running('stale')])
    markSessionGone(SID)
    $gateway.set({ request: vi.fn() } as never)

    await stopBackgroundProcess(SID, 'stale')

    expect(items()).toEqual([])
  })

  it('dismisses a stale process row while the gateway is disconnected', async () => {
    reconcileBackgroundProcesses(SID, [running('disconnected')])
    markSessionGone(SID)
    $gateway.set(null as never)

    await stopBackgroundProcess(SID, 'disconnected')

    expect(items()).toEqual([])
  })

  it('keeps the row and reports failure when the gateway is disconnected', async () => {
    reconcileBackgroundProcesses(SID, [running('unreachable')])
    $gateway.set(null as never)
    vi.mocked(notifyError).mockClear()

    await stopBackgroundProcess(SID, 'unreachable')

    expect(items()).toEqual([expect.objectContaining({ id: 'unreachable', state: 'running' })])
    expect(notifyError).toHaveBeenCalledWith(expect.any(Error), 'Could not stop the process')
  })

  it('dismisses and latches when Stop discovers the runtime is gone', async () => {
    const request = vi.fn(async () => {
      throw new Error('session not found')
    })

    reconcileBackgroundProcesses(SID, [running('rejected')])
    $gateway.set({ request } as never)

    await stopBackgroundProcess(SID, 'rejected')
    await stopBackgroundProcess(SID, 'rejected')

    expect(items()).toEqual([])
    expect(request).toHaveBeenCalledTimes(1)
  })
})

// ── Review-thread hardenings on the guard (#94950) ───────────────────────────
describe('refreshBackgroundProcesses dead-session guard hardenings', () => {
  beforeEach(() => {
    $backgroundStatusBySession.set({})
    resetBackgroundPollingGuard()
  })

  afterEach(() => {
    vi.useRealTimers()
    $gateway.set(null as never)
    resetBackgroundPollingGuard()
  })

  it('matches the structured 4001 code, not a message substring, when a code is present', () => {
    // Structured gateway rejection: the code decides, both directions.
    expect(isSessionGoneForBackgroundPolling(new JsonRpcGatewayError('session not found', { code: 4001 }))).toBe(true)
    expect(isSessionGoneForBackgroundPolling(new JsonRpcGatewayError('gone', { code: 4001 }))).toBe(true)

    // An unrelated coded error whose text merely MENTIONS the phrase must not
    // latch — that would freeze the status stack on a healthy session.
    expect(
      isSessionGoneForBackgroundPolling(
        new JsonRpcGatewayError('tool failed: upstream said session not found', { code: 5007 })
      )
    ).toBe(false)

    // Codeless errors keep the message fallback (legacy frames).
    expect(isSessionGoneForBackgroundPolling(new JsonRpcGatewayError('session not found'))).toBe(true)
  })

  it('a full guard reset (runtime re-mint) resumes polling every latched session', async () => {
    const request = vi.fn(async () => {
      throw new JsonRpcGatewayError('session not found', { code: 4001 })
    })

    $gateway.set({ request } as never)

    await refreshBackgroundProcesses(SID)
    await refreshBackgroundProcesses('sess-2')
    await refreshBackgroundProcesses(SID)
    await refreshBackgroundProcesses('sess-2')
    expect(request).toHaveBeenCalledTimes(2)

    // Gateway reconnect re-mints runtimes: the no-arg reset (wired at the
    // reconnect seams) must clear every latched id, not just one.
    resetBackgroundPollingGuard()
    await refreshBackgroundProcesses(SID)
    await refreshBackgroundProcesses('sess-2')

    expect(request).toHaveBeenCalledTimes(4)
  })

  it('ignores a slower earlier process.list response that resolves after a newer snapshot', async () => {
    type ProcessListResponse = { processes: ReturnType<typeof running>[] }
    let resolveFirst!: (value: ProcessListResponse) => void
    let resolveSecond!: (value: ProcessListResponse) => void
    let call = 0

    const request = vi.fn(() => {
      call += 1

      if (call === 1) {
        return new Promise<ProcessListResponse>(resolve => {
          resolveFirst = resolve
        })
      }

      return new Promise<ProcessListResponse>(resolve => {
        resolveSecond = resolve
      })
    })

    $gateway.set({ request } as never)

    const older = refreshBackgroundProcesses(SID)
    const newer = refreshBackgroundProcesses(SID)

    resolveSecond({ processes: [running('bg-1', 'pnpm dev')] })
    await newer
    expect(items()).toEqual([expect.objectContaining({ id: 'bg-1', state: 'running' })])

    // The earlier in-flight call finishes last with [] — it must not clobber bg-1.
    resolveFirst({ processes: [] })
    await older
    expect(items()).toEqual([expect.objectContaining({ id: 'bg-1', state: 'running' })])
  })

  it('applies overlapping slow reads in order instead of dropping every one', async () => {
    type ProcessListResponse = { processes: Record<string, unknown>[] }
    const pending: ((value: ProcessListResponse) => void)[] = []

    const request = vi.fn(() => new Promise<ProcessListResponse>(resolve => pending.push(resolve)))

    // A finished row arms its linger timer; keep it off the real clock.
    vi.useFakeTimers()
    $gateway.set({ request } as never)
    reconcileBackgroundProcesses(SID, [running('bg-1')])

    // Each read outlives the 5s poll, so the next one starts before it answers.
    const first = refreshBackgroundProcesses(SID)
    const second = refreshBackgroundProcesses(SID)

    pending[0]({ processes: [exited('bg-1', 0)] })
    await first
    expect(items()).toEqual([expect.objectContaining({ id: 'bg-1', state: 'done' })])

    const third = refreshBackgroundProcesses(SID)
    pending[1]({ processes: [exited('bg-1', 0)] })
    pending[2]({ processes: [exited('bg-1', 0)] })
    await Promise.all([second, third])
    expect(items()).toEqual([expect.objectContaining({ id: 'bg-1', state: 'done' })])
  })

  it('keeps an older successful read when a newer overlapping read fails', async () => {
    type ProcessListResponse = { processes: Record<string, unknown>[] }
    let resolveOlder!: (value: ProcessListResponse) => void
    let rejectNewer!: (error: Error) => void
    let call = 0

    const request = vi.fn(() => {
      call += 1

      return call === 1
        ? new Promise<ProcessListResponse>(resolve => {
            resolveOlder = resolve
          })
        : new Promise<ProcessListResponse>((_resolve, reject) => {
            rejectNewer = reject
          })
    })

    $gateway.set({ request } as never)

    const older = refreshBackgroundProcesses(SID)
    const newer = refreshBackgroundProcesses(SID)

    rejectNewer(new Error('socket closed'))
    await newer
    resolveOlder({ processes: [running('bg-2')] })
    await older
    expect(items()).toEqual([expect.objectContaining({ id: 'bg-2', state: 'running' })])
  })

  it('drops a read that was still in flight when the session background was reset', async () => {
    let resolveRead!: (value: { processes: Record<string, unknown>[] }) => void

    const request = vi.fn(
      () =>
        new Promise<{ processes: Record<string, unknown>[] }>(resolve => {
          resolveRead = resolve
        })
    )

    $gateway.set({ request } as never)

    const read = refreshBackgroundProcesses(SID)
    resetSessionBackground(SID)
    resolveRead({ processes: [running('bg-abandoned')] })
    await read
    expect(items()).toEqual([])
  })

  it('ignores a session-not-found answer to a read issued before a same-id rebind', async () => {
    let rejectStale!: (error: Error) => void
    let call = 0

    const request = vi.fn(() => {
      call += 1

      return call === 1
        ? new Promise((_resolve, reject) => {
            rejectStale = reject
          })
        : Promise.resolve({ processes: [] })
    })

    $gateway.set({ request } as never)

    const stale = refreshBackgroundProcesses(SID)
    resetBackgroundPollingGuardAfterRebind('session.resume', { session_id: SID }, { session_id: SID })
    rejectStale(new Error('session not found'))
    await stale

    // The rebound session is alive: the next poll still goes to the wire.
    await refreshBackgroundProcesses(SID)
    expect(request).toHaveBeenCalledTimes(2)
  })

  it('ignores a session-not-found answer to a read that a newer successful read overtook', async () => {
    let rejectOlder!: (error: Error) => void
    let call = 0

    const request = vi.fn(() => {
      call += 1

      return call === 1
        ? new Promise((_resolve, reject) => {
            rejectOlder = reject
          })
        : Promise.resolve({ processes: [running('bg-3')] })
    })

    $gateway.set({ request } as never)

    const older = refreshBackgroundProcesses(SID)
    await refreshBackgroundProcesses(SID)
    rejectOlder(new Error('session not found'))
    await older

    await refreshBackgroundProcesses(SID)
    expect(request).toHaveBeenCalledTimes(3)
  })

  it('drops an older success that lands after a newer read reported the session gone', async () => {
    let resolveOlder!: (value: { processes: Record<string, unknown>[] }) => void
    let call = 0

    const request = vi.fn(() => {
      call += 1

      return call === 1
        ? new Promise<{ processes: Record<string, unknown>[] }>(resolve => {
            resolveOlder = resolve
          })
        : Promise.reject(new Error('session not found'))
    })

    $gateway.set({ request } as never)

    const older = refreshBackgroundProcesses(SID)
    await refreshBackgroundProcesses(SID)
    resolveOlder({ processes: [running('bg-stale')] })
    await older

    // Nothing polls a gone session, so a painted row would never clear.
    expect(items()).toEqual([])
  })
})
