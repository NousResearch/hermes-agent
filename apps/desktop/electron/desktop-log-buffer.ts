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
  /** Length at which the buffer flushes without waiting for the timer. */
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
  // Serializes appends: a second write must not overtake the first.
  let pending: Promise<void> = Promise.resolve()

  const take = (): string => {
    const chunk = buffer
    buffer = ''

    return chunk
  }

  const cancel = (): void => {
    if (timer !== null) {
      clearTimeout(timer)
      timer = null
    }
  }

  const flushSync = (): void => {
    if (!buffer) {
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

  const flushAsync = (): Promise<void> => {
    if (!buffer) {
      return pending
    }

    const chunk = take()

    pending = pending
      .then(async () => {
        await deps.mkdir(deps.directory)
        await deps.rotate()
        await deps.appendFile(deps.path, chunk)
      })
      .catch(() => undefined)

    return pending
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
