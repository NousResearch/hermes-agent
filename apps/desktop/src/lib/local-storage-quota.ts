// A browser origin's localStorage is one hard-capped store shared by everything the renderer
// persists there: the prepared-submission journal, the pending-submission records, the
// transcript-tail cache, preferences. A write the browser refuses for quota means the store is
// full, not that the value is bad — and it must not fail the user's action (a send, an admission
// record). These helpers make room from data the caller names disposable, retry, and tell the
// caller when nothing fits so it can decide what an unstored entry costs.

/** Whether a storage write failed only because the origin's localStorage is full. */
export function isQuotaExceededError(error: unknown): boolean {
  if (typeof error !== 'object' || error === null) {
    return false
  }

  const { code, message, name } = error as { code?: unknown; message?: unknown; name?: unknown }

  // Chromium and WebKit: QuotaExceededError (legacy code 22).
  // Firefox: NS_ERROR_DOM_QUOTA_REACHED (legacy code 1014).
  return (
    name === 'QuotaExceededError' || name === 'NS_ERROR_DOM_QUOTA_REACHED' ||
    code === 22 || code === 1014 ||
    (typeof message === 'string' && /quota/i.test(message))
  )
}

/**
 * Store one localStorage entry, making room when the origin is full. `reclaim` yields steps that
 * each drop data the caller named disposable; the write is retried after every step, so the first
 * steps that make enough room are the only ones that run. True means the entry is stored. False
 * means it did not fit even with everything disposable gone — the caller decides what an unstored
 * entry costs. A failure that is not the quota (denied storage) still throws.
 */
export function writeLocalStorageWithReclaim(
  key: string,
  value: string,
  reclaim: () => Iterable<() => void>
): boolean {
  const attempt = (): boolean => {
    try {
      window.localStorage.setItem(key, value)

      return true
    } catch (error) {
      if (!isQuotaExceededError(error)) {
        throw error
      }

      return false
    }
  }

  if (attempt()) {
    return true
  }

  for (const drop of reclaim()) {
    drop()

    if (attempt()) {
      return true
    }
  }

  return false
}
