/**
 * `Promise.all` with a ceiling on in-flight calls.
 *
 * The per-profile sidebar reads fan out over every remote profile, and each
 * read takes a socket from the same 50-slot JSON pool interactive calls use.
 * Unbounded, one refresh burst against a stalled gateway can take the entire
 * pool (#HADESK-916), so the fan-out keeps at most `limit` reads on the wire.
 *
 * Results keep their input order, exactly like `Promise.all`. A rejection
 * surfaces to the caller (like `Promise.all`) while reads already in flight
 * finish in the background; callers that per-item catch their own errors — as
 * the sidebar reads do — see the same results as before.
 */
export async function mapWithConcurrency<T, R>(
  items: readonly T[],
  limit: number,
  mapItem: (item: T, index: number) => Promise<R>
): Promise<R[]> {
  const results: R[] = new Array(items.length)
  const workers = Math.min(Math.max(1, Math.floor(limit)), items.length)
  let next = 0
  // Set when a worker rejects: the caller already saw the failure (like
  // `Promise.all`), so surviving workers must not launch items nobody is
  // waiting for — against a stalled gateway each launch takes a pool socket.
  let failed = false

  const consume = async (): Promise<void> => {
    while (!failed && next < items.length) {
      const index = next
      next += 1

      try {
        results[index] = await mapItem(items[index], index)
      } catch (error) {
        failed = true

        throw error
      }
    }
  }

  await Promise.all(Array.from({ length: workers }, consume))

  return results
}
