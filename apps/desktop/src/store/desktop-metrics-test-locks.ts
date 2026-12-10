import { vi } from 'vitest'

import {
  type captureDesktopMetricsGate,
  DESKTOP_METRICS_STATE_KEY,
  type DesktopMetricsGate,
  persistDesktopMetricsForTests
} from './desktop-metrics'

/** Use the production consent seam, bound to the renderer module actually under test. */
export async function setMetricsGate(
  capture: typeof captureDesktopMetricsGate,
  next: DesktopMetricsGate,
  decided = true
): Promise<boolean> {
  return (await capture())(next, decided)
}

/** Let queued aggregate writes (each one a short coordination phase) land. Under fake timers,
 *  advance them by zero instead. */
export function settleMetrics(): Promise<void> {
  return new Promise(resolve => setTimeout(resolve, 0))
}

export interface StoredDay {
  actions: Record<string, number>
  botCount: number
  day: string
  frames?: Record<string, number>
  modes?: Record<string, unknown>
  visibleMs?: number
}

export interface StoredMetricsRecord {
  pending: StoredDay[]
  today: StoredDay
  [key: string]: unknown
}

/** One stored aggregate per scope, in its pre-split shape, assembled from the per-day and meta
 *  keys. Buffered counters are written locally first (never the outbox). */
export function storedMetricsRecords(): StoredMetricsRecord[] {
  persistDesktopMetricsForTests()

  const today = new Date().toISOString().slice(0, 10)
  const records = new Map<string, { days: StoredDay[]; meta: Record<string, unknown> | null }>()
  const keys = Array.from({ length: window.localStorage.length }, (_, index) => window.localStorage.key(index) ?? '')

  for (const key of keys) {
    const at = key.indexOf(':frames:')

    if (!key.startsWith(`${DESKTOP_METRICS_STATE_KEY}:`) || at < 0) {
      continue
    }

    const scope = key.slice(DESKTOP_METRICS_STATE_KEY.length + 1, at)
    const suffix = key.slice(at + ':frames:'.length)
    const value = JSON.parse(window.localStorage.getItem(key) ?? 'null')

    if (value === null || !scope) {
      continue
    }

    const record = records.get(scope) ?? { days: [], meta: null }

    if (suffix === 'meta') {
      record.meta = value as Record<string, unknown>
    } else if (suffix.startsWith('day:')) {
      record.days.push(value as StoredDay)
    } else {
      continue
    }

    records.set(scope, record)
  }

  return [...records.entries()]
    .sort(([left], [right]) => left.localeCompare(right))
    .map(([, record]) => ({
      ...(record.meta ?? {}),
      pending: record.days.filter(day => day.day !== today),
      today: record.days.find(day => day.day === today) ?? { actions: {}, botCount: 0, day: today, modes: {} },
      v: 1
    }))
}

/** The stored daily aggregates as text; empty when nothing is collected. */
export function storedMetricsAggregate(): string {
  return storedMetricsRecords()
    .map(record => JSON.stringify(record))
    .join('')
}

/** Deterministic idle Web Lock acquisition for tests that advance the wall clock synchronously. */
export function immediateMetricsLocks(): void {
  const waiting: (() => void)[] = []
  let owned = false

  const release = () => {
    owned = false
    waiting.shift()?.()
  }

  vi.stubGlobal('navigator', {
    locks: {
      request: (_key: string, run: () => unknown) => {
        const result = Promise.withResolvers<unknown>()

        const acquire = () => {
          owned = true

          try {
            const value = run()

            if (value instanceof Promise) {
              void value.then(result.resolve, result.reject).finally(release)
            } else {
              result.resolve(value)
              release()
            }
          } catch (error) {
            result.reject(error)
            release()
          }
        }

        if (owned) {
          waiting.push(acquire)
        } else {
          acquire()
        }

        return result.promise
      }
    }
  })
}

/** Only the browser transaction API is doubled: real metric journals, snapshots and backend-latch
 * assertions remain in the tests. Requests acquire ownership asynchronously, one transaction at
 * a time, and completion/abort release it before the next transaction's request can run. */
export function indexedDbMetricsLocks(): { abortNext: (after?: number) => void; close: () => void } {
  interface Request {
    onsuccess?: () => void
  }
  interface Transaction {
    aborted: boolean
    onabort?: () => void
    oncomplete?: () => void
    request?: Request
  }
  const waiting: Transaction[] = []
  let busy = false
  let abortAfter: number | undefined

  const pump = () => {
    if (busy || waiting.length === 0) {
      return
    }

    busy = true
    const transaction = waiting.shift()!

    setTimeout(() => {
      if (abortAfter === 0) {
        abortAfter = undefined
        transaction.aborted = true
      } else {
        if (abortAfter !== undefined) {
          abortAfter -= 1
        }

        transaction.request?.onsuccess?.()
      }

      setTimeout(() => {
        if (transaction.aborted) {
          transaction.onabort?.()
        } else {
          transaction.oncomplete?.()
        }

        busy = false
        pump()
      }, 0)
    }, 0)
  }

  const database: {
    close: () => void
    createObjectStore: () => void
    onversionchange?: () => void
    transaction: () => unknown
  } = {
    close: () => undefined,
    createObjectStore: () => undefined,
    transaction: () => {
      const transaction: Transaction = { aborted: false }

      return Object.assign(transaction, {
        abort: () => {
          transaction.aborted = true
        },
        objectStore: () => ({
          get: () => {
            const request: Request = {}

            transaction.request = request
            waiting.push(transaction)
            pump()

            return request
          }
        })
      })
    }
  }

  vi.stubGlobal('navigator', {})
  vi.stubGlobal('indexedDB', {
    open: () => {
      const request: Request & { onupgradeneeded?: () => void; result: typeof database } = { result: database }

      setTimeout(() => {
        request.onupgradeneeded?.()
        request.onsuccess?.()
      }, 0)

      return request
    }
  })

  return {
    abortNext: (after = 0) => {
      abortAfter = after
    },
    close: () => database.onversionchange?.()
  }
}
