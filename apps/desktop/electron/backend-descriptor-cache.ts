/**
 * Ownership helpers for the main-process descriptor cache (`backendPool` in
 * main.ts): keyed promises for gateway connection descriptors, never process
 * handles. A dial yields at the `gateway ensure` / update-clearance awaits, so
 * a profile delete, a retirement, or a faster sibling dial can replace or
 * forget the entry underneath it. Both helpers compare by identity so the
 * loser of that race can neither evict the winner nor resurrect itself.
 */

export interface BackendDescriptorEntry {
  connectionPromise: Promise<unknown> | null
}

/** Drop a failed entry — only if it is still the installed one. */
export function forgetFailedDescriptor<TEntry extends BackendDescriptorEntry>(
  cache: Map<string, TEntry>,
  key: string,
  entry: TEntry
): void {
  if (cache.get(key) === entry) {
    cache.delete(key)
  }
}

/** Refuse to complete a dial whose entry is no longer the installed one. */
export function assertDescriptorStillOwned<TEntry extends BackendDescriptorEntry>(
  cache: Map<string, TEntry>,
  key: string,
  entry: TEntry
): void {
  if (cache.get(key) !== entry) {
    throw new Error(`Profile backend start for "${key}" was cancelled before spawn.`)
  }
}

/** Whether `candidate` is the descriptor `failed` names: the same object, or a shallow copy of it
 *  (the registry hands out `{ ...descriptor, connectionId }`), which shares its endpoint object. */
export function sameGatewayDescriptor(candidate: unknown, failed: unknown): boolean {
  if (!candidate || !failed) {
    return false
  }

  if (candidate === failed) {
    return true
  }

  const endpoint = (failed as { gatewayEndpoint?: unknown }).gatewayEndpoint

  return Boolean(endpoint) && (candidate as { gatewayEndpoint?: unknown }).gatewayEndpoint === endpoint
}

/**
 * Retire the entry at `key` when it holds the descriptor a redial found stale (`failed`), and only
 * then: another descriptor cached there, or installed while the check awaited, stays. Without
 * `failed` the caller named the key itself, and its entry is retired. Returns whether it was.
 */
export async function forgetStaleDescriptor<TEntry extends BackendDescriptorEntry>(
  cache: Map<string, TEntry>,
  key: string,
  failed?: unknown
): Promise<boolean> {
  const entry = cache.get(key)

  if (!entry) {
    return false
  }

  if (failed !== undefined) {
    const descriptor = await Promise.resolve(entry.connectionPromise).catch(() => null)

    if (!sameGatewayDescriptor(descriptor, failed)) {
      return false
    }
  }

  if (cache.get(key) !== entry) {
    return false
  }

  cache.delete(key)

  return true
}

/**
 * Retire the stale descriptor a non-local connection handed out for `profile`: its own entry, else
 * the connection's default entry. A named profile on an SSH host rides that default backend
 * (`resolveSharedSshProfileBackend` returns a copy of it, cached under no key of its own), so the
 * dead descriptor lives there. Matched by identity, as `forgetStaleDescriptor`; without `failed`
 * only the profile's own entry is retired. Returns the key retired, or null.
 */
export async function forgetStaleConnectionDescriptor<TEntry extends BackendDescriptorEntry>(
  cache: Map<string, TEntry>,
  scopeKey: (profile: string) => string,
  profile: unknown,
  failed?: unknown
): Promise<null | string> {
  const own = scopeKey(String(profile ?? '').trim() || 'default')

  for (const key of failed === undefined ? [own] : new Set([own, scopeKey('default')])) {
    if (await forgetStaleDescriptor(cache, key, failed)) {
      return key
    }
  }

  return null
}

/** The primary's cached descriptor, as `backendConnectionState` holds it. */
export interface PrimaryDescriptorSlot {
  clearPromiseForAttempt(attempt: { generation: number; promise: Promise<unknown> | null }): boolean
  getPromise(): Promise<unknown> | null
  startAttempt(): { generation: number; promise: Promise<unknown> | null }
}

/**
 * Retire the descriptor a redial found stale (`failed`) wherever it is cached: one of `keys`, else
 * the primary. Matched by identity only, so a route that resolved elsewhere (a forced-local child
 * beside a primary still caching another host) retires exactly the failed entry and leaves the
 * rest alone. Returns the key retired, `'primary'`, or null.
 */
export async function retireFailedDescriptor<TEntry extends BackendDescriptorEntry>(
  cache: Map<string, TEntry>,
  keys: readonly string[],
  failed: unknown,
  primary: PrimaryDescriptorSlot
): Promise<null | string> {
  for (const key of new Set(keys)) {
    if (await forgetStaleDescriptor(cache, key, failed)) {
      return key
    }
  }

  const current = primary.getPromise()

  if (!current || !sameGatewayDescriptor(await Promise.resolve(current).catch(() => null), failed)) {
    return null
  }

  const attempt = primary.startAttempt()
  attempt.promise = current

  return primary.clearPromiseForAttempt(attempt) ? 'primary' : null
}
