/**
 * Platform-safe watcher wrapper (#118974): darwin polls asynchronously to avoid
 * libuv's synchronous uv__fsevents_close semaphore wait; win32 trips to polling
 * on an event storm; linux forwards raw fs.watch events directly.
 */

import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import { afterEach, beforeEach, describe, expect, test, vi } from 'vitest'

import {
  DARWIN_WATCH_POLL_MS,
  dirWatchSnapshot,
  fileWatchSnapshot,
  guardedFileWatch,
  guardedWatch,
  type GuardedWatchOptions,
  prefersPollingWatch,
  stormBreakerArmed,
  WATCH_STORM_MAX_EVENTS,
  WATCH_STORM_POLL_MS,
  WATCH_STORM_WINDOW_MS,
  watchFileInParentDir,
  type WatchListener
} from './watch-storm-breaker'

function fakeWatcher() {
  let listener: WatchListener | null = null
  const close = vi.fn()

  return {
    close,
    emit(times = 1, filename = 'x') {
      for (let i = 0; i < times; i += 1) {
        listener?.('rename', filename)
      }
    },
    watch: (l: WatchListener) => {
      listener = l

      return { close }
    }
  }
}

function setup(platform: string, overrides: Partial<GuardedWatchOptions> = {}) {
  const fw = fakeWatcher()
  let snap = 'a'
  const onEvent = vi.fn()
  const onPollChange = vi.fn()
  const onTrip = vi.fn()

  const guard = guardedWatch({
    platform,
    watch: fw.watch,
    onEvent,
    snapshot: () => snap,
    onPollChange,
    onTrip,
    ...overrides
  })

  return {
    fw,
    guard,
    onEvent,
    onPollChange,
    onTrip,
    setSnap: (s: string) => {
      snap = s
    }
  }
}

describe('guardedWatch', () => {
  beforeEach(() => {
    vi.useFakeTimers()
  })

  afterEach(() => {
    vi.useRealTimers()
  })

  test('arms only on win32 and prefers polling only on darwin', () => {
    expect(stormBreakerArmed('win32')).toBe(true)
    expect(stormBreakerArmed('darwin')).toBe(false)
    expect(stormBreakerArmed('linux')).toBe(false)

    expect(prefersPollingWatch('darwin')).toBe(true)
    expect(prefersPollingWatch('win32')).toBe(false)
    expect(prefersPollingWatch('linux')).toBe(false)
  })

  test('forwards events under the threshold and stays on the watcher', () => {
    const { fw, guard, onEvent } = setup('win32')

    fw.emit(WATCH_STORM_MAX_EVENTS)

    expect(onEvent).toHaveBeenCalledTimes(WATCH_STORM_MAX_EVENTS)
    expect(fw.close).not.toHaveBeenCalled()
    expect(guard.mode()).toBe('watch')
  })

  test('the window resets, so a steady rate under the threshold never trips', () => {
    const { fw, guard } = setup('win32')

    for (let i = 0; i < 5; i += 1) {
      fw.emit(WATCH_STORM_MAX_EVENTS)
      vi.advanceTimersByTime(WATCH_STORM_WINDOW_MS)
    }

    expect(guard.mode()).toBe('watch')
    expect(fw.close).not.toHaveBeenCalled()
  })

  test('a win32 storm closes the watcher, drops further events, and polls', () => {
    const { fw, guard, onEvent, onPollChange, onTrip, setSnap } = setup('win32')

    fw.emit(WATCH_STORM_MAX_EVENTS)
    fw.emit(1, 'target.md')
    fw.emit(50_000)

    expect(fw.close).toHaveBeenCalledTimes(1)
    expect(guard.mode()).toBe('poll')
    expect(onTrip).toHaveBeenCalledTimes(1)
    // The event that crosses the threshold is still forwarded; only the
    // events queued behind it are dropped.
    expect(onEvent).toHaveBeenCalledTimes(WATCH_STORM_MAX_EVENTS + 1)
    expect(onEvent).toHaveBeenLastCalledWith('rename', 'target.md')

    // Unchanged snapshot: no change reported.
    vi.advanceTimersByTime(WATCH_STORM_POLL_MS * 3)
    expect(onPollChange).not.toHaveBeenCalled()

    // Changed snapshot: reported once per change on the next poll.
    setSnap('b')
    vi.advanceTimersByTime(WATCH_STORM_POLL_MS - 1)
    expect(onPollChange).not.toHaveBeenCalled()
    vi.advanceTimersByTime(1)
    expect(onPollChange).toHaveBeenCalledTimes(1)
    vi.advanceTimersByTime(WATCH_STORM_POLL_MS * 2)
    expect(onPollChange).toHaveBeenCalledTimes(1)
  })

  test('the same storm on linux is forwarded untouched', () => {
    const { fw, guard, onEvent, onTrip } = setup('linux')

    fw.emit(WATCH_STORM_MAX_EVENTS * 3)

    expect(onEvent).toHaveBeenCalledTimes(WATCH_STORM_MAX_EVENTS * 3)
    expect(fw.close).not.toHaveBeenCalled()
    expect(onTrip).not.toHaveBeenCalled()
    expect(guard.mode()).toBe('watch')
  })

  test('darwin starts in poll mode and never creates an fs.watch handle', () => {
    const watchSpy = vi.fn(() => ({ close: vi.fn() }))
    let snap = 'v1'
    const onPollChange = vi.fn()
    const onTrip = vi.fn()

    const guard = guardedWatch({
      platform: 'darwin',
      watch: watchSpy,
      onEvent: vi.fn(),
      snapshot: () => snap,
      onPollChange,
      onTrip
    })

    expect(watchSpy).not.toHaveBeenCalled()
    expect(onTrip).not.toHaveBeenCalled()
    expect(guard.mode()).toBe('poll')

    vi.advanceTimersByTime(DARWIN_WATCH_POLL_MS * 2)
    expect(onPollChange).not.toHaveBeenCalled()

    snap = 'v2'
    vi.advanceTimersByTime(DARWIN_WATCH_POLL_MS)
    expect(onPollChange).toHaveBeenCalledTimes(1)

    guard.close()
    guard.close()
    expect(guard.mode()).toBe('closed')
    expect(vi.getTimerCount()).toBe(0)
  })

  test('async snapshot detects changes, treats rejection as null, skips overlapping polls, and ignores post-close resolves', async () => {
    let snap: string | Error = ''
    let pendingResolve: ((v: string) => void) | null = null
    let calls = 0
    const onPollChange = vi.fn()

    const guard = guardedWatch({
      platform: 'darwin',
      watch: vi.fn(() => ({ close: vi.fn() })),
      onEvent: vi.fn(),
      pollMs: 500,
      snapshot: () => {
        calls += 1
        if (calls === 3) {
          return new Promise<string>(resolve => {
            pendingResolve = resolve
          })
        }
        if (snap instanceof Error) {
          return Promise.reject(snap)
        }

        return Promise.resolve(snap)
      },
      onPollChange
    })

    // Flush baseline snapshot (call 1 -> '')
    await Promise.resolve()
    expect(calls).toBe(1)

    // Call 2: target vanishes (rejection -> null, distinct from '')
    snap = new Error('ENOENT')
    vi.advanceTimersByTime(500)
    await Promise.resolve()
    await Promise.resolve()
    expect(onPollChange).toHaveBeenCalledTimes(1)

    // Call 3: slow async poll stays in flight across two ticks; call 4 must not overlap
    vi.advanceTimersByTime(500)
    expect(calls).toBe(3)
    vi.advanceTimersByTime(1000)
    expect(calls).toBe(3)

    // Closing while call 3 is in flight suppresses its late resolution
    guard.close()
    ;(pendingResolve as ((v: string) => void) | null)?.('late-value')
    await Promise.resolve()
    expect(onPollChange).toHaveBeenCalledTimes(1)
    expect(vi.getTimerCount()).toBe(0)
  })

  test('win32 trip with an async deferred baseline skips ticks until ready and reconciles once on settle', async () => {
    let resolveBaseline: ((v: string) => void) | null = null
    let calls = 0
    const { fw, guard, onPollChange } = setup('win32', {
      snapshot: () => {
        calls += 1
        if (calls === 1) {
          return new Promise<string>(resolve => {
            resolveBaseline = resolve
          })
        }

        return Promise.resolve('v2')
      }
    })

    fw.emit(WATCH_STORM_MAX_EVENTS + 1)
    expect(guard.mode()).toBe('poll')
    expect(calls).toBe(1)

    // Ticks while async baseline is still pending must not overlap
    vi.advanceTimersByTime(WATCH_STORM_POLL_MS * 2)
    expect(calls).toBe(1)
    expect(onPollChange).not.toHaveBeenCalled()

    // Resolving the async baseline emits once so writes during the storm handoff are not absorbed
    ;(resolveBaseline as ((v: string) => void) | null)?.('v1')
    await Promise.resolve()
    await Promise.resolve()
    expect(onPollChange).toHaveBeenCalledTimes(1)

    // Subsequent poll sees v2 !== v1 and emits again
    vi.advanceTimersByTime(WATCH_STORM_POLL_MS)
    await Promise.resolve()
    await Promise.resolve()
    expect(onPollChange).toHaveBeenCalledTimes(2)
    guard.close()
  })

  test('darwin close during a pending async baseline suppresses late resolution', async () => {
    let resolveBaseline: ((v: string) => void) | null = null
    const onPollChange = vi.fn()
    const guard = guardedWatch({
      platform: 'darwin',
      watch: vi.fn(() => ({ close: vi.fn() })),
      onEvent: vi.fn(),
      pollMs: 500,
      snapshot: () =>
        new Promise<string>(resolve => {
          resolveBaseline = resolve
        }),
      onPollChange
    })

    guard.close()
    ;(resolveBaseline as ((v: string) => void) | null)?.('v1')
    await Promise.resolve()
    await Promise.resolve()
    expect(onPollChange).not.toHaveBeenCalled()
    expect(vi.getTimerCount()).toBe(0)
  })

  test('win32 close during a pending post-trip baseline suppresses the reconcile emit', async () => {
    let resolveBaseline: ((v: string) => void) | null = null
    const { fw, guard, onPollChange } = setup('win32', {
      snapshot: () =>
        new Promise<string>(resolve => {
          resolveBaseline = resolve
        })
    })

    fw.emit(WATCH_STORM_MAX_EVENTS + 1)
    guard.close()
    ;(resolveBaseline as ((v: string) => void) | null)?.('v1')
    await Promise.resolve()
    await Promise.resolve()

    expect(onPollChange).not.toHaveBeenCalled()
    expect(vi.getTimerCount()).toBe(0)
  })

  test('darwin with pre-captured initialSnapshot catches an edit made right after start without a spurious emit', async () => {
    let snap = 'v1'
    const onPollChange = vi.fn()
    const guard = guardedWatch({
      platform: 'darwin',
      watch: vi.fn(() => ({ close: vi.fn() })),
      onEvent: vi.fn(),
      pollMs: 500,
      initialSnapshot: 'v1',
      snapshot: () => Promise.resolve(snap),
      onPollChange
    })

    // Unchanged on first tick: no spurious reload on open
    vi.advanceTimersByTime(500)
    await Promise.resolve()
    await Promise.resolve()
    expect(onPollChange).not.toHaveBeenCalled()

    // Edit lands immediately after start: detected on the next poll
    snap = 'v2'
    vi.advanceTimersByTime(500)
    await Promise.resolve()
    await Promise.resolve()
    expect(onPollChange).toHaveBeenCalledTimes(1)
    guard.close()
  })

  test('darwin initialSnapshot reports an edit that lands before the first read resolves', async () => {
    let snap = 'v1'
    const onPollChange = vi.fn()
    const guard = guardedWatch({
      platform: 'darwin',
      watch: vi.fn(() => ({ close: vi.fn() })),
      onEvent: vi.fn(),
      pollMs: 500,
      initialSnapshot: 'v1',
      // Like fs.promises.stat, the read sees the file as it is when it resolves.
      snapshot: () => Promise.resolve().then(() => snap),
      onPollChange
    })

    // The save lands after the watch id is returned, before any read resolves.
    snap = 'v2'
    await vi.advanceTimersByTimeAsync(500)
    await Promise.resolve()
    await Promise.resolve()

    expect(onPollChange).toHaveBeenCalledTimes(1)
    guard.close()
  })

  test('close() stops the poll and is idempotent', () => {
    const { fw, guard, onPollChange, setSnap } = setup('win32')

    fw.emit(WATCH_STORM_MAX_EVENTS + 1)
    guard.close()
    guard.close()

    setSnap('b')
    vi.advanceTimersByTime(WATCH_STORM_POLL_MS * 3)

    expect(onPollChange).not.toHaveBeenCalled()
    expect(fw.close).toHaveBeenCalledTimes(1)
    expect(guard.mode()).toBe('closed')
    expect(vi.getTimerCount()).toBe(0)
  })

  test('close() before a trip closes the watcher once', () => {
    const { fw, guard } = setup('win32')

    guard.close()

    expect(fw.close).toHaveBeenCalledTimes(1)
    expect(guard.mode()).toBe('closed')
  })

  test('a throwing snapshot (target vanished) is treated as a change, not a crash', () => {
    let gone = false

    const { fw, onPollChange } = setup('win32', {
      snapshot: () => {
        if (gone) {
          throw new Error('ENOENT')
        }

        return 'a'
      }
    })

    fw.emit(WATCH_STORM_MAX_EVENTS + 1)
    gone = true
    vi.advanceTimersByTime(WATCH_STORM_POLL_MS)

    expect(onPollChange).toHaveBeenCalledTimes(1)
  })

  test('an empty directory vanishing is still a change (error is not the empty snapshot)', () => {
    let gone = false

    const { fw, onPollChange } = setup('win32', {
      snapshot: () => {
        if (gone) {
          throw new Error('ENOENT')
        }

        return ''
      }
    })

    fw.emit(WATCH_STORM_MAX_EVENTS + 1)
    gone = true
    vi.advanceTimersByTime(WATCH_STORM_POLL_MS)

    expect(onPollChange).toHaveBeenCalledTimes(1)
  })
})

describe('watch snapshots', () => {
  const at = new Date('2026-01-01T00:00:00Z')
  let dir = ''

  beforeEach(() => {
    dir = fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-watch-snapshot-'))
  })

  afterEach(() => {
    fs.rmSync(dir, { recursive: true, force: true })
  })

  test('fileWatchSnapshot sees a same-size replacement that keeps the old mtime', async () => {
    const target = path.join(dir, 'plugin.js')
    const staged = path.join(dir, 'plugin.js.tmp')

    fs.writeFileSync(target, 'aaaa')
    fs.utimesSync(target, at, at)
    const before = await fileWatchSnapshot(target)

    fs.writeFileSync(staged, 'bbbb')
    fs.utimesSync(staged, at, at)
    fs.renameSync(staged, target)

    expect(await fileWatchSnapshot(target)).not.toBe(before)
  })

  test('dirWatchSnapshot sees an entry removed and recreated under the same name', async () => {
    fs.mkdirSync(path.join(dir, 'plugin-a'))
    fs.utimesSync(dir, at, at)
    const before = await dirWatchSnapshot(dir)

    fs.rmdirSync(path.join(dir, 'plugin-a'))
    fs.mkdirSync(path.join(dir, 'plugin-a'))

    expect(await dirWatchSnapshot(dir)).not.toBe(before)
  })

  test('watchFileInParentDir catches creation and atomic temp+rename while ignoring sibling files', async () => {
    const target = path.join(dir, 'prefs.json')
    const staged = path.join(dir, 'prefs.json.tmp')
    const sibling = path.join(dir, 'other.json')
    const onChange = vi.fn()
    // On macOS guardedWatch intentionally polls instead of calling fs.watch, so keep pollMs short there.
    const pollMs = process.platform === 'darwin' ? 100 : 5000
    const stop = watchFileInParentDir(target, onChange, { pollMs })

    try {
      // Unrelated sibling file should not trigger onChange (when kernel provides filename).
      fs.writeFileSync(sibling, 'ignore')
      await new Promise(resolve => setTimeout(resolve, 100))
      expect(onChange).not.toHaveBeenCalled()

      // Creating target via atomic temp+rename triggers onChange promptly (well under 5000ms pollMs).
      fs.writeFileSync(staged, '{"v":1}')
      fs.renameSync(staged, target)
      await vi.waitFor(() => expect(onChange).toHaveBeenCalled(), { timeout: 1500 })

      // Replacing target via atomic temp+rename triggers again.
      const afterCreate = onChange.mock.calls.length
      fs.writeFileSync(staged, '{"v":2}')
      fs.renameSync(staged, target)
      await vi.waitFor(() => expect(onChange.mock.calls.length).toBeGreaterThan(afterCreate), { timeout: 1500 })
    } finally {
      stop()
    }
  })

  test('a file watch refused by the OS watch limit polls; a directory watch and other errors still throw', () => {
    vi.useFakeTimers()

    try {
      const refuse = (code: string) => () => {
        throw Object.assign(new Error(`${code}: System limit for number of file watchers reached`), { code })
      }

      let snap = 'a'
      const onPollChange = vi.fn()
      const options = (code: string) => ({
        onEvent: vi.fn(),
        onPollChange,
        platform: 'linux',
        snapshot: () => snap,
        watch: refuse(code)
      })

      for (const code of ['ENOSPC', 'EMFILE']) {
        expect(() => guardedWatch(options(code))).toThrow(code)
        onPollChange.mockClear()
        const guard = guardedFileWatch(options(code))

        snap += 'b'
        vi.advanceTimersByTime(WATCH_STORM_POLL_MS)
        expect(onPollChange).toHaveBeenCalledOnce()
        guard.close()
        snap += 'c'
        vi.advanceTimersByTime(WATCH_STORM_POLL_MS)
        expect(onPollChange).toHaveBeenCalledOnce()
      }

      expect(() => guardedFileWatch(options('EACCES'))).toThrow('EACCES')
    } finally {
      vi.useRealTimers()
    }
  })

  test('guardedWatch switches to polling when the underlying watcher emits a runtime error', () => {
    let emitError: ((err: Error) => void) | undefined
    let snap = 'v1'
    let pollFn: (() => void) | undefined
    const close = vi.fn()
    const onPollChange = vi.fn()
    const guarded = guardedWatch({
      clearInterval: () => undefined,
      onEvent: vi.fn(),
      onPollChange,
      platform: 'linux',
      pollMs: 100,
      setInterval: fn => {
        pollFn = fn

        return 1
      },
      snapshot: () => snap,
      watch: (_listener, onError) => {
        emitError = onError

        return { close }
      }
    })

    expect(guarded.mode()).toBe('watch')
    emitError?.(Object.assign(new Error('EPERM'), { code: 'EPERM' }))
    expect(close).toHaveBeenCalledTimes(1)
    expect(guarded.mode()).toBe('poll')

    snap = 'v2'
    pollFn?.()
    expect(onPollChange).toHaveBeenCalledTimes(1)
    guarded.close()
  })
})
