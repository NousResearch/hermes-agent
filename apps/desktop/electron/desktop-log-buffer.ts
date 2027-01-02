/**
 * The `desktop.log` writer: an in-memory buffer that lands on disk through an
 * async, coalesced flush.
 *
 * A synchronous `appendFileSync` on the Electron main thread freezes every
 * window's IPC for as long as the disk takes to accept the write — and the
 * hot paths (a failed `hermes:api` invoke, a renderer error toast) fire while
 * the disk is already full or thrashing, so the freeze becomes the incident
 * (#HADESK-916). Writes therefore go through `fs.promises` here, one in flight
 * at a time and coalesced behind a trailing timer; a full disk (`ENOSPC`) or
 * any other failure is swallowed, because logging must never surface as an
 * unhandled rejection or a crash.
 *
 * `flushAsync`/`flushSync` are injected rather than imported so the buffer is
 * unit-testable without Electron; `flushSync` remains for the two places the
 * event loop may never run again (process exit, crash forensics).
 */

export interface DesktopLogBufferDeps {
  /** File the buffer is appended to. */
  path: string
  /** Directory `path` lives in (created before an append). */
  directory: string
  /** Trailing delay before a buffered chunk is written. */
  flushMs: number
  /** Batch threshold and backlog limit. An idle writer can take one larger entry. */
  maxChars: number
  appendFile(path: string, chunk: string): Promise<void>
  appendFileSync(path: string, chunk: string): void
  mkdir(directory: string): Promise<void>
  mkdirSync(directory: string): void
  rotate(): Promise<void>
  rotateSync(): void
}

export interface DesktopLogBuffer {
  /** Drop the pending timer without writing (process teardown). */
  cancel(): void
  /** Write everything buffered so far; resolves even when the write failed. */
  flushAsync(): Promise<void>
  /** Write everything buffered so far, blocking the caller (exit/crash only). */
  flushSync(): void
  /** Append a formatted chunk, flushing now once it reaches `maxChars`. */
  push(chunk: string): void
  /** Write the buffer after `flushMs` of quiet, unless already scheduled. */
  schedule(): void
}

export function createDesktopLogBuffer(deps: DesktopLogBufferDeps): DesktopLogBuffer {
  let buffer = ''
  let timer: ReturnType<typeof setTimeout> | null = null
  // Keep one batch in flight and one available to the shutdown flush.
  let pending: Promise<void> | null = null
  let dropped = 0

  const take = (): string => {
    const chunk = dropped ? `${buffer}[desktop.log] dropped ${dropped} log entries\n` : buffer
    buffer = ''
    dropped = 0

    return chunk
  }

  const cancel = (): void => {
    if (timer !== null) {
      clearTimeout(timer)
      timer = null
    }
  }

  const flushSync = (): void => {
    if (!buffer && !dropped) {
      return
    }

    const chunk = take()

    try {
      deps.mkdirSync(deps.directory)
      deps.rotateSync()
      deps.appendFileSync(deps.path, chunk)
    } catch {
      // Logging must never block app startup/shutdown.
    }
  }

  const append = async (chunk: string): Promise<void> => {
    try {
      await deps.mkdir(deps.directory)
      await deps.rotate()
      await deps.appendFile(deps.path, chunk)
    } catch {
      // A failed append must not strand the next batch.
    }
  }

  const drain = async (): Promise<void> => {
    while (buffer || dropped) {
      await append(take())
    }
    pending = null
  }

  const flushAsync = (): Promise<void> => {
    if (!pending && (buffer || dropped)) {
      pending = drain()
    }
    return pending ?? Promise.resolve()
  }

  const schedule = (): void => {
    if (timer !== null) {
      return
    }

    timer = setTimeout(() => {
      timer = null
      void flushAsync()
    }, deps.flushMs)
  }

  const push = (chunk: string): void => {
    const overflow = buffer.length + chunk.length > deps.maxChars
    if (pending && overflow) {
      dropped++
      schedule()

      return
    }
    if (buffer && overflow && chunk.length <= deps.maxChars) {
      void flushAsync()
    }
    buffer += chunk

    if (buffer.length >= deps.maxChars) {
      cancel()
      void flushAsync()

      return
    }

    schedule()
  }

  return { cancel, flushAsync, flushSync, push, schedule }
}
