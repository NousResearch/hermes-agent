import { normalizeBasePath, randomUuid } from '@hermes/shared'

/**
 * Storage backends for browser ambient cue deduplication.
 *
 * Keeps key encoding, non-destructive per-generation `localStorage` mirrors,
 * and atomic IndexedDB `readwrite` transactions behind a small claim-store
 * interface so `browser-ambient-cue.ts` owns only cross-tab coordination.
 */

const IDB_NAME = 'hermes-browser-ambient-cues'
const IDB_STORE_NAME = 'ledgers'
const IDB_VERSION = 1
const STORAGE_ENTRY_PREFIX = 'hermes:browser:ambient-cue:'
const STORAGE_KEY_PREFIX = 'hermes:browser:ambient-cues:'

export type IdBClaimResult = { at: number; outcome: 'claimed' } | { outcome: 'duplicate' } | null

export interface StoredClaimLookup {
  at: number
  found: boolean
  readable: boolean
}

export interface BrowserAmbientCueClaimStore {
  claimIndexedDb: (key: string) => Promise<IdBClaimResult>
  close: () => void
  readStorage: (key: string, current: number) => StoredClaimLookup
  scopeKey: string
  writeStorage: (key: string, at: number, current: number) => boolean
}

export interface BrowserAmbientCueStoreOptions {
  basePath?: string
  now: () => number
  onOpenLifecycle: () => void
  ttlFor: (key: string) => number
}

function encodeKeySegment(value: string): string {
  // Reversible segment encoding escaping `%` and `:` without rejecting unpaired UTF-16 surrogates.
  return value.replace(/[%:]/g, ch => (ch === '%' ? '%25' : '%3A'))
}

function decodeKeySegment(value: string): null | string {
  if (/%(?!(?:25|3A))/i.test(value)) {
    return null
  }

  return value.replace(/%(25|3A)/gi, (_, hex: string) => (hex === '25' ? '%' : ':'))
}

export function ambientCueStorageKey(basePath = ''): string {
  return `${STORAGE_KEY_PREFIX}${normalizeBasePath(basePath) || '/'}`
}

export function ambientCueEntryPrefix(basePath = '', key?: string): string {
  const scopePrefix = `${STORAGE_ENTRY_PREFIX}${encodeKeySegment(normalizeBasePath(basePath) || '/')}:`

  return key === undefined ? scopePrefix : `${scopePrefix}${encodeKeySegment(key)}:`
}

export function isExpired(at: number, current: number, ttl: number): boolean {
  return !Number.isFinite(at) || current - at >= ttl || at - current > ttl
}

export function pruneLedger(entries: Map<string, number>, current: number, ttlFor: (key: string) => number): boolean {
  let changed = false

  for (const [entryKey, at] of entries) {
    if (isExpired(at, current, ttlFor(entryKey))) {
      entries.delete(entryKey)
      changed = true
    }
  }

  return changed
}

function parseLedgerValue(
  raw: unknown,
  current: number,
  ttlFor: (key: string) => number
): { entries: Map<string, number>; pruned: boolean } {
  const entries = new Map<string, number>()

  if (raw === undefined || raw === null) {
    return { entries, pruned: false }
  }

  if (typeof raw !== 'object' || Array.isArray(raw)) {
    return { entries, pruned: true }
  }

  let pruned = false

  for (const [entryKey, value] of Object.entries(raw)) {
    if (typeof value !== 'number' || isExpired(value, current, ttlFor(entryKey))) {
      pruned = true
      continue
    }

    entries.set(entryKey, value)
  }

  return { entries, pruned }
}

function getStorage(): Storage | null {
  if (typeof window === 'undefined') {
    return null
  }

  try {
    return window.localStorage
  } catch {
    return null
  }
}

function getIndexedDbFactory(): IDBFactory | null {
  try {
    const factory = typeof window !== 'undefined' ? window.indexedDB : globalThis.indexedDB

    return typeof factory?.open === 'function' ? factory : null
  } catch {
    return null
  }
}

function parseStoredTimestamp(raw: null | string): number {
  if (raw === null || raw.trim() === '') {
    return Number.NaN
  }

  return Number(raw)
}

function decodeCueKeyFromStorageKey(storageKey: string, entryPrefix: string): null | string {
  const remainder = storageKey.slice(entryPrefix.length)
  const separatorIndex = remainder.indexOf(':')

  if (separatorIndex < 0) {
    return null
  }

  return decodeKeySegment(remainder.slice(0, separatorIndex))
}

function readStoredClaim(
  entryPrefix: string,
  key: string,
  current: number,
  ttlFor: (entryKey: string) => number
): StoredClaimLookup {
  const storage = getStorage()

  if (!storage) {
    return { at: Number.NaN, found: false, readable: false }
  }

  const cuePrefix = `${entryPrefix}${encodeKeySegment(key)}:`
  let count = 0

  try {
    count = storage.length
  } catch {
    return { at: Number.NaN, found: false, readable: false }
  }

  // Probe getItem readability even when storage is empty (e.g. SecurityError on getItem).
  if (count === 0) {
    try {
      storage.getItem(cuePrefix)
    } catch {
      return { at: Number.NaN, found: false, readable: false }
    }

    return { at: Number.NaN, found: false, readable: true }
  }

  let latestAt = Number.NaN

  for (let index = 0; index < count; index += 1) {
    let storageKey: null | string

    try {
      storageKey = storage.key(index)
    } catch {
      return { at: Number.NaN, found: false, readable: false }
    }

    if (!storageKey || !storageKey.startsWith(cuePrefix)) {
      continue
    }

    let raw: null | string

    try {
      raw = storage.getItem(storageKey)
    } catch {
      return { at: Number.NaN, found: false, readable: false }
    }

    if (raw === null) {
      continue
    }

    const at = parseStoredTimestamp(raw)

    // Reads stay strictly non-destructive so a stale renderer seeing an old expired entry
    // never deletes a peer's newer renewal.
    if (!isExpired(at, current, ttlFor(key)) && (Number.isNaN(latestAt) || at > latestAt)) {
      latestAt = at
    }
  }

  return Number.isNaN(latestAt)
    ? { at: Number.NaN, found: false, readable: true }
    : { at: latestAt, found: true, readable: true }
}

function pruneExpiredStoredClaims(
  storage: Storage,
  entryPrefix: string,
  current: number,
  ttlFor: (entryKey: string) => number
): void {
  let count = 0

  try {
    count = storage.length
  } catch {
    return
  }

  const expiredKeys: string[] = []

  for (let index = 0; index < count; index += 1) {
    let storageKey: null | string

    try {
      storageKey = storage.key(index)
    } catch {
      break
    }

    if (!storageKey || !storageKey.startsWith(entryPrefix)) {
      continue
    }

    let raw: null | string

    try {
      raw = storage.getItem(storageKey)
    } catch {
      continue
    }

    // Leave unreadable/unreplicated keys alone; only remove generation keys confirmed expired or corrupt.
    if (raw === null) {
      continue
    }

    const cueKey = decodeCueKeyFromStorageKey(storageKey, entryPrefix)

    if (cueKey === null || isExpired(parseStoredTimestamp(raw), current, ttlFor(cueKey))) {
      expiredKeys.push(storageKey)
    }
  }

  for (const storageKey of expiredKeys) {
    try {
      storage.removeItem(storageKey)
    } catch {
      // Best-effort cleanup of expired generation key.
    }
  }
}

function writeStoredClaim(
  entryPrefix: string,
  key: string,
  at: number,
  current: number,
  ttlFor: (entryKey: string) => number
): boolean {
  const storage = getStorage()

  if (!storage) {
    return false
  }

  // Each write gets its own generation key so sweeping an expired generation in another
  // renderer's stale snapshot can never delete this live renewal.
  const entryKey = `${entryPrefix}${encodeKeySegment(key)}:${at}:${randomUuid()}`
  const encoded = String(at)

  try {
    storage.setItem(entryKey, encoded)
    pruneExpiredStoredClaims(storage, entryPrefix, current, ttlFor)

    return true
  } catch {
    pruneExpiredStoredClaims(storage, entryPrefix, current, ttlFor)

    try {
      storage.setItem(entryKey, encoded)

      return true
    } catch {
      return false
    }
  }
}

function createIndexedDbLedgerStore(onOpenLifecycle: () => void) {
  let db: IDBDatabase | null = null
  let opening: Promise<IDBDatabase | null> | null = null

  const close = () => {
    opening = null

    if (!db) {
      return
    }

    const active = db
    db = null
    active.onversionchange = null
    active.onclose = null

    try {
      active.close()
    } catch {
      // Ignore already-closed database errors.
    }
  }

  const open = (): Promise<IDBDatabase | null> => {
    if (db) {
      return Promise.resolve(db)
    }

    if (opening) {
      return opening
    }

    const factory = getIndexedDbFactory()

    if (!factory) {
      return Promise.resolve(null)
    }

    opening = new Promise<IDBDatabase | null>(resolve => {
      let request: IDBOpenDBRequest

      try {
        request = factory.open(IDB_NAME, IDB_VERSION)
      } catch {
        opening = null
        resolve(null)

        return
      }

      request.onupgradeneeded = () => {
        const upgrading = request.result

        if (!upgrading.objectStoreNames.contains(IDB_STORE_NAME)) {
          upgrading.createObjectStore(IDB_STORE_NAME)
        }
      }

      request.onsuccess = () => {
        const opened = request.result
        opening = null
        db = opened
        onOpenLifecycle()
        opened.onversionchange = () => {
          if (db === opened) {
            close()
          }
        }
        opened.onclose = () => {
          if (db === opened) {
            db = null
          }
        }
        resolve(opened)
      }

      request.onerror = () => {
        opening = null
        resolve(null)
      }

      request.onblocked = () => {
        opening = null
        resolve(null)
      }
    })

    return opening
  }

  const runTransaction = (
    database: IDBDatabase,
    scopeKey: string,
    entryPrefix: string,
    key: string,
    now: () => number,
    ttlFor: (k: string) => number
  ): Promise<IdBClaimResult> =>
    new Promise<IdBClaimResult>(resolve => {
      let tx: IDBTransaction

      try {
        tx = database.transaction(IDB_STORE_NAME, 'readwrite')
      } catch {
        resolve(null)

        return
      }

      const store = tx.objectStore(IDB_STORE_NAME)
      let result: IdBClaimResult = null

      const getReq = store.get(scopeKey)

      getReq.onsuccess = () => {
        const current = now()
        const { entries, pruned } = parseLedgerValue(getReq.result, current, ttlFor)
        const stored = readStoredClaim(entryPrefix, key, current, ttlFor)
        let merged = false

        if (stored.found) {
          const existing = entries.get(key)

          if (existing === undefined || stored.at > existing) {
            entries.set(key, stored.at)
            merged = true
          }
        }

        if (entries.has(key)) {
          result = { outcome: 'duplicate' }

          if (pruned || merged) {
            if (entries.size === 0) {
              store.delete(scopeKey)
            } else {
              store.put(Object.fromEntries(entries), scopeKey)
            }
          }

          return
        }

        entries.set(key, current)
        store.put(Object.fromEntries(entries), scopeKey)
        result = { at: current, outcome: 'claimed' }
      }

      tx.oncomplete = () => resolve(result)
      tx.onerror = () => resolve(null)
      tx.onabort = () => resolve(null)
    })

  const claim = async (
    scopeKey: string,
    entryPrefix: string,
    key: string,
    now: () => number,
    ttlFor: (k: string) => number
  ): Promise<IdBClaimResult> => {
    const database = await open()

    if (!database) {
      return null
    }

    const first = await runTransaction(database, scopeKey, entryPrefix, key, now, ttlFor)

    if (first !== null) {
      return first
    }

    // Reopen once if the cached connection closed externally before the transaction started.
    if (db === database) {
      close()
    }

    const reopened = await open()

    return reopened ? runTransaction(reopened, scopeKey, entryPrefix, key, now, ttlFor) : null
  }

  return { claim, close }
}

export function createBrowserAmbientCueStore(options: BrowserAmbientCueStoreOptions): BrowserAmbientCueClaimStore {
  const scopeKey = ambientCueStorageKey(options.basePath)
  const entryPrefix = ambientCueEntryPrefix(options.basePath)
  const idbStore = createIndexedDbLedgerStore(options.onOpenLifecycle)

  return {
    claimIndexedDb: (key: string) => {
      if (!getIndexedDbFactory()) {
        return Promise.resolve(null)
      }

      return idbStore.claim(scopeKey, entryPrefix, key, options.now, options.ttlFor)
    },
    close: () => idbStore.close(),
    readStorage: (key: string, current: number) => readStoredClaim(entryPrefix, key, current, options.ttlFor),
    scopeKey,
    writeStorage: (key: string, at: number, current: number) =>
      writeStoredClaim(entryPrefix, key, at, current, options.ttlFor)
  }
}
