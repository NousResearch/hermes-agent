/**
 * Saving a stateful kept app's entries: the page posts its whole entry set on every change, the
 * host waits `delayMs` for it to settle and writes the last set. `settled()` is the barrier the
 * Snapshot export waits on, so the exported file holds what the user sees, not what the debounce
 * had written before it.
 */

export type KeptAppEntries = Record<string, string>

export interface KeptAppSaveQueue {
  /** Write `pending` now, without waiting for the delay. */
  flush(): void
  /** The page's latest entries: written at most the delay after the first unsaved change. */
  queue(entries: KeptAppEntries): void
  /** Writes everything queued, waits for every write in flight, and rejects when the latest one
   *  failed (retrying that write once first), so a caller never reads older entries as current.
   *  Failures of the writes it starts are left to the caller to report. */
  settled(): Promise<void>
}

export function createKeptAppSaveQueue(
  write: (entries: KeptAppEntries) => Promise<void>,
  onError: (reason: unknown) => void,
  delayMs: number
): KeptAppSaveQueue {
  let timer: null | ReturnType<typeof setTimeout> = null
  let pending: KeptAppEntries | null = null
  const inFlight = new Set<Promise<void>>()
  let started = 0
  let decided = 0
  // The entries of the latest write that failed, while no later write has succeeded.
  let failed: KeptAppEntries | null = null
  let failure: unknown = null

  // `quiet`: the caller reports this write's failure itself (the Snapshot), so no second toast.
  const writePending = (quiet: boolean) => {
    if (timer !== null) {
      clearTimeout(timer)
      timer = null
    }

    if (!pending) {
      return
    }

    const entries = pending
    const seq = ++started
    pending = null

    const done = write(entries).then(
      () => {
        if (seq > decided) {
          decided = seq
          failed = null
          failure = null
        }
      },
      reason => {
        if (seq > decided) {
          decided = seq
          failed = entries
          failure = reason
        }

        if (!quiet) {
          onError(reason)
        }
      }
    )

    inFlight.add(done)
    void done.finally(() => inFlight.delete(done))
  }

  const flush = () => writePending(false)

  const drain = async () => {
    while (inFlight.size > 0) {
      await Promise.all([...inFlight])
    }
  }

  return {
    flush,
    queue(entries) {
      pending = entries
      timer ??= setTimeout(flush, delayMs)
    },
    async settled() {
      writePending(true)
      await drain()

      if (failed && !pending) {
        pending = failed
        writePending(true)
        await drain()
      }

      if (failed) {
        throw failure
      }
    }
  }
}
