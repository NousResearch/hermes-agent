import { forgetFailedDescriptor } from './backend-descriptor-cache'
import { assertNotPassiveSpawn } from './host-backend-singleton'

const SERVICE_RETRY_BASE_MS = 60_000
const SERVICE_RETRY_MAX_MS = 5 * SERVICE_RETRY_BASE_MS
const SERVICE_START_REFUSALS = new Set(['service_start_failed', 'service_identity_unverified'])

interface FailedStart {
  error: Error
  delayMs: number
  retryAt: number
}

interface ForcedLocalPoolEntry<T> {
  connectionPromise: Promise<T> | null
  remoteBaseUrl: null | string
}

interface ForcedLocalBackendDeps<T> {
  pool: Map<string, ForcedLocalPoolEntry<T>>
  start: (profile: string, entry: ForcedLocalPoolEntry<T>, poolKey: string) => Promise<T>
  onError: (profile: string, error: unknown) => void
}

export function createForcedLocalBackendDialer<T>({ pool, start, onError }: ForcedLocalBackendDeps<T>) {
  // Renderer ladders belong to individual windows. Suppress actual starts
  // here, where all windows share this pool, even after a failure evicts it.
  const failures = new Map<string, FailedStart>()
  return (profile: string, poolKey: string, { passive = false, retry = false } = {}): Promise<T> => {
    const existing = pool.get(poolKey)
    if (existing?.connectionPromise) {
      return existing.connectionPromise
    }

    // Keep this a rejected Promise for IPC callers, without wrapping and losing the shared dial.
    try {
      assertNotPassiveSpawn(passive, poolKey)
    } catch (error) {
      return Promise.reject(error)
    }
    const previous = failures.get(poolKey)
    if (!retry && previous && Date.now() < previous.retryAt) {
      return Promise.reject(previous.error)
    }

    const entry: ForcedLocalPoolEntry<T> = { connectionPromise: null, remoteBaseUrl: null }
    entry.connectionPromise = start(profile, entry, poolKey).then(
      descriptor => {
        if (pool.get(poolKey) === entry) {
          failures.delete(poolKey)
        }
        return descriptor
      },
      error => {
        if (
          pool.get(poolKey) === entry &&
          error instanceof Error &&
          'reasonCode' in error &&
          typeof error.reasonCode === 'string' &&
          SERVICE_START_REFUSALS.has(error.reasonCode)
        ) {
          const delayMs = previous ? Math.min(SERVICE_RETRY_MAX_MS, previous.delayMs * 2) : SERVICE_RETRY_BASE_MS
          failures.set(poolKey, { error, delayMs, retryAt: Date.now() + delayMs })
        }
        onError(profile, error)
        forgetFailedDescriptor(pool, poolKey, entry)
        throw error
      }
    )
    pool.set(poolKey, entry)
    return entry.connectionPromise
  }
}
