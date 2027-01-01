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
 *   events forward directly on the underlying `fs.watch` handle.
 */

import fs from 'node:fs'
import path from 'node:path'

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
  watch: (listener: WatchListener, onError?: (error: Error) => void) => ClosableWatcher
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

  if (pollOnly) {
    startPolling(options.pollMs ?? DARWIN_WATCH_POLL_MS)
  } else {
    const onWatchError = () => {
      if (state === 'watch') {
        trip()
      }
    }

    watcher = options.watch(
      (eventType, filename) => {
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
      },
      onWatchError
    )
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

// Linux refuses a new fs.watch once the user's inotify budget is spent (ENOSPC:
// max_user_watches, EMFILE: max_user_instances). Every process of that user (editors, file
// sync) shares it, so this is host state, not a fault of the watched path.
const WATCH_LIMIT_ERROR_CODES = new Set(['EMFILE', 'ENOSPC'])

/** `guardedWatch` for one file: when the OS watch limit refuses the watch, poll the file instead of
 *  failing. Directory watches keep the refusal, because a directory snapshot misses nested changes
 *  that their caller's own rescan (the plugin loader) finds. */
export function guardedFileWatch(options: GuardedWatchOptions): GuardedWatch {
  try {
    return guardedWatch(options)
  } catch (error) {
    const code = String((error as NodeJS.ErrnoException | null)?.code)

    if (!WATCH_LIMIT_ERROR_CODES.has(code)) {
      throw error
    }

    console.warn(`[hermes] fs.watch refused (${code}: OS watch limit); polling the file instead`)

    // `darwin` is guardedWatch's poll-only platform.
    return guardedWatch({ ...options, platform: 'darwin', pollMs: options.pollMs ?? WATCH_STORM_POLL_MS })
  }
}

export interface WatchFileInParentDirOptions {
  platform?: string
  pollMs?: number
}

async function safeFileWatchSnapshot(filePath: string): Promise<string> {
  try {
    return await fileWatchSnapshot(filePath)
  } catch {
    return ''
  }
}

function unrefInterval(fn: () => void, ms: number): ReturnType<typeof setInterval> {
  const handle = setInterval(fn, ms)
  handle.unref?.()

  return handle
}

/** Watch a single file that may not exist yet or be replaced via atomic
 *  temp+rename without incurring `fs.watchFile`'s libuv stat-poll wake-ups on
 *  Linux/Windows. On Linux (`inotify`) and Windows (storm-broken `fs.watch`),
 *  watches the parent directory and filters events to `basename(filePath)`.
 *  On macOS (where `fs.watch` close blocks on FSEvents, #118974) or when the
 *  parent directory cannot be watched, falls back to unref'd polling. */
export function watchFileInParentDir(
  filePath: string,
  onChange: () => void,
  options: WatchFileInParentDirOptions = {}
): () => void {
  const platform = options.platform ?? process.platform
  const pollMs = options.pollMs ?? WATCH_STORM_POLL_MS
  const dir = path.dirname(filePath)
  const base = path.basename(filePath)

  try {
    const guarded = guardedWatch({
      platform,
      pollMs,
      setInterval: unrefInterval,
      watch: (listener, onError) => {
        const watcher = fs.watch(dir, { persistent: false }, listener)
        watcher.on('error', err => onError?.(err))

        return watcher
      },
      onEvent: (_eventType, filename) => {
        if (filename == null || filename.toString() === base) {
          onChange()
        }
      },
      snapshot: () => safeFileWatchSnapshot(filePath),
      onPollChange: onChange
    })

    return () => guarded.close()
  } catch {
    const onStat = () => onChange()
    fs.watchFile(filePath, { interval: pollMs, persistent: false }, onStat)

    return () => fs.unwatchFile(filePath, onStat)
  }
}
