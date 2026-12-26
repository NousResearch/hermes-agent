/**
 * Platform-safe wrapper around raw fs.watch handles (#118974, bug 042).
 *
 * - On macOS (`darwin`), libuv backs `fs.watch` with FSEvents on a single
 *   shared CFRunLoop thread, and `watcher.close()` (`uv__fsevents_close`)
 *   synchronously blocks the main thread on `uv_sem_wait` until that thread
 *   finishes any in-flight `fseventsd` Mach RPC (`f2d_register_rpc` /
 *   `FSEventStreamStop`). Under concurrent multi-session disk churn this
 *   stalls the Electron main process (observed up to 11.1 s in production
 *   `desktop.log` and up to 77.3 ms per 6-watch batch on a clean macOS VM).
 *   On `darwin`, `guardedWatch` skips `fs.watch` entirely and polls
 *   `snapshot()` (async `fs.promises.stat` or `readdir` in production) so
 *   closing a watch is always O(1) non-blocking.
 *
 * - On Windows (`win32`), `ReadDirectoryChangesW` can flood a single `fs.watch`
 *   handle with hundreds of thousands of `rename` events per second (observed:
 *   180k/s on the desktop-plugins dir). Past `maxEvents` within `windowMs`,
 *   `guardedWatch` closes the FSWatcher and falls back to slow snapshot polling.
 *
 * - On Linux (`linux`), `inotify_rm_watch` is non-blocking and storm-free, so
 *   events forward directly on the underlying `fs.watch` handle. A watch the OS
 *   refuses for lack of inotify budget polls `snapshot()` instead of failing the
 *   caller (see WATCH_LIMIT_ERROR_CODES).
 */

import fs from 'node:fs'

export const WATCH_STORM_MAX_EVENTS = 1000
export const WATCH_STORM_WINDOW_MS = 1000
export const WATCH_STORM_POLL_MS = 5000
export const DARWIN_WATCH_POLL_MS = 1000

export async function fileWatchSnapshot(filePath: string): Promise<string> {
  const stat = await fs.promises.stat(filePath)

  return `${stat.ino}:${stat.mtimeMs}:${stat.ctimeMs}:${stat.size}`
}

export async function dirWatchSnapshot(watchDir: string): Promise<string> {
  const [stat, entries] = await Promise.all([fs.promises.stat(watchDir), fs.promises.readdir(watchDir)])

  return `${stat.mtimeMs}:${stat.ctimeMs}\0${entries.sort().join('\0')}`
}

export type WatchListener = (eventType: string, filename: string | Buffer | null) => void

export interface ClosableWatcher {
  close(): void
}

export interface GuardedWatchOptions {
  /** Platform as data (process.platform in production) so tests can pick. */
  platform: string
  /** Create the underlying watcher (fs.watch in production). */
  watch: (listener: WatchListener) => ClosableWatcher
  /** Forwarded for every event while in watch mode. */
  onEvent: WatchListener
  /** Cheap fingerprint of the watched target, compared between polls. */
  snapshot: () => string | Promise<string>
  /** Pre-captured baseline for poll-only mode so edits right after start are never absorbed. */
  initialSnapshot?: string | null
  /** Called in poll mode when the snapshot changed since the last poll. */
  onPollChange: () => void
  /** Called once when the win32 storm breaker trips (logging). */
  onTrip?: (info: { events: number; windowMs: number }) => void
  /** Called once when the OS watch limit refused the watch and polling took over (logging). */
  onWatchLimit?: (code: string) => void
  now?: () => number
  setInterval?: (fn: () => void, ms: number) => unknown
  clearInterval?: (handle: unknown) => void
  maxEvents?: number
  windowMs?: number
  pollMs?: number
}

export interface GuardedWatch {
  close(): void
  mode(): 'watch' | 'poll' | 'closed'
}

/**
 * Linux refuses a new fs.watch once the user's inotify budget is spent
 * (ENOSPC: max_user_watches; EMFILE: max_user_instances), a limit shared with
 * every other process of that user (editors, file sync). That is host state,
 * not a fault of the watched path, so the watch degrades to the same poll.
 */
const WATCH_LIMIT_ERROR_CODES = new Set(['EMFILE', 'ENOSPC'])

function watchLimitErrorCode(error: unknown): string | null {
  const code = (error as NodeJS.ErrnoException | null)?.code

  return typeof code === 'string' && WATCH_LIMIT_ERROR_CODES.has(code) ? code : null
}

/** The log lines a watch of `dir` writes when it falls back to polling. */
export function watchFallbackLogs(dir: string): Pick<GuardedWatchOptions, 'onTrip' | 'onWatchLimit'> {
  return {
    onTrip: ({ events, windowMs }) =>
      console.warn(`[hermes] fs.watch storm on ${dir} (${events} events within ${windowMs}ms); polling instead`),
    onWatchLimit: code => console.warn(`[hermes] fs.watch refused on ${dir} (${code}: OS watch limit); polling instead`)
  }
}

export function stormBreakerArmed(platform: string): boolean {
  return platform === 'win32'
}

export function prefersPollingWatch(platform: string): boolean {
  return platform === 'darwin'
}

function isPromiseLike<T>(value: unknown): value is PromiseLike<T> {
  return (
    value !== null &&
    (typeof value === 'object' || typeof value === 'function') &&
    typeof (value as PromiseLike<T>).then === 'function'
  )
}

/**
 * `null` = the snapshot failed (target removed or unreadable). Kept distinct
 * from the empty string, which is the valid snapshot of an empty directory, so
 * an empty directory vanishing still compares as a change.
 */
function readSnapshot(snapshot: () => string | Promise<string>, onValue: (value: string | null) => void): boolean {
  let result: string | Promise<string>

  try {
    result = snapshot()
  } catch {
    onValue(null)

    return false
  }

  if (isPromiseLike<string>(result)) {
    Promise.resolve(result).then(
      value => onValue(value),
      () => onValue(null)
    )

    return true
  }

  onValue(result)

  return false
}

export function guardedWatch(options: GuardedWatchOptions): GuardedWatch {
  const now = options.now ?? Date.now
  const startInterval = options.setInterval ?? ((fn, ms) => setInterval(fn, ms))
  const stopInterval = options.clearInterval ?? (handle => clearInterval(handle as ReturnType<typeof setInterval>))
  const maxEvents = options.maxEvents ?? WATCH_STORM_MAX_EVENTS
  const windowMs = options.windowMs ?? WATCH_STORM_WINDOW_MS
  const armed = stormBreakerArmed(options.platform)
  const pollOnly = prefersPollingWatch(options.platform)

  let state: 'watch' | 'poll' | 'closed' = pollOnly ? 'poll' : 'watch'
  let windowStart = now()
  let count = 0
  let pollHandle: unknown = null
  let watcher: ClosableWatcher | null = null

  const startPolling = (intervalMs: number, emitOnAsyncBaseline = false) => {
    state = 'poll'
    let last: string | null = options.initialSnapshot !== undefined ? options.initialSnapshot : null
    let baselineReady = options.initialSnapshot !== undefined
    let inFlight = false
    let baselinePending = false

    if (!baselineReady) {
      baselinePending = readSnapshot(options.snapshot, value => {
        inFlight = false

        if (state === 'closed') {
          return
        }

        last = value
        baselineReady = true

        if (emitOnAsyncBaseline && baselinePending) {
          options.onPollChange()
        }
      })

      if (baselinePending) {
        inFlight = true
      }
    }

    pollHandle = startInterval(() => {
      if (state === 'closed' || inFlight || !baselineReady) {
        return
      }

      const pending = readSnapshot(options.snapshot, next => {
        inFlight = false

        if (state === 'closed') {
          return
        }

        if (next !== last) {
          last = next
          options.onPollChange()
        }
      })

      if (pending) {
        inFlight = true
      }
    }, intervalMs)
  }

  const trip = () => {
    watcher?.close()
    watcher = null
    const pollMs = options.pollMs ?? WATCH_STORM_POLL_MS
    options.onTrip?.({ events: count, windowMs })
    // Emit once if the baseline snapshot resolves asynchronously so a target
    // write landing between trip() and baseline resolution is never absorbed.
    startPolling(pollMs, true)
  }

  const listener: WatchListener = (eventType, filename) => {
    if (state !== 'watch') {
      return
    }

    if (armed) {
      const t = now()

      if (t - windowStart >= windowMs) {
        windowStart = t
        count = 0
      }

      count += 1

      if (count > maxEvents) {
        // Trip first so the baseline snapshot is taken before the consumer
        // reacts, then forward this event: it may be the one change the
        // consumer cares about (a target-file write after 1000 sibling
        // events), and the poll baseline already includes it.
        trip()
        options.onEvent(eventType, filename)

        return
      }
    }

    options.onEvent(eventType, filename)
  }

  if (pollOnly) {
    startPolling(options.pollMs ?? DARWIN_WATCH_POLL_MS)
  } else {
    try {
      watcher = options.watch(listener)
    } catch (error) {
      const code = watchLimitErrorCode(error)

      if (!code) {
        throw error
      }

      options.onWatchLimit?.(code)
      startPolling(options.pollMs ?? WATCH_STORM_POLL_MS)
    }
  }

  return {
    close() {
      if (state === 'closed') {
        return
      }

      state = 'closed'
      watcher?.close()
      watcher = null

      if (pollHandle !== null) {
        stopInterval(pollHandle)
        pollHandle = null
      }
    },
    mode: () => state
  }
}
