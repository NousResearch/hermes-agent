import { normalizeBasePath, randomUuid } from '@hermes/shared'

import { SPEECH_CLAIM_TTL_MS } from '../../electron/event-dedupe'

/**
 * Cross-tab arbiter for Webapp ambient cues (turn-end sounds and spoken replies).
 *
 * Matches Electron's `electron/event-dedupe.ts` semantics: `speak:*` keys hold
 * for `SPEECH_CLAIM_TTL_MS` (10 min), everything else keeps the 1 s window, and
 * expired entries are pruned by TTL on every claim without evicting live keys.
 *
 * Coordination ladder:
 * 1. Atomic IndexedDB `readwrite` transaction scoped by `basePath`. Unlike
 *    `localStorage` — whose per-renderer `CachedStorageArea` in Chromium updates
 *    asynchronously across processes — an IndexedDB `readwrite` transaction
 *    reads from and commits to the browser process directly while serializing
 *    overlapping store access across all same-origin tabs over both
 *    HTTPS/localhost and plain-HTTP LAN origins.
 * 2. When IndexedDB is unavailable or blocked (`SecurityError` /
 *    `QuotaExceededError`), a lazy `BroadcastChannel` contention window paired
 *    with best-effort `localStorage` breaks ties deterministically across tabs.
 * 3. If IndexedDB, `BroadcastChannel`, and `localStorage` are all unavailable,
 *    falls back to per-tab in-memory deduplication so a single tab always fails
 *    open to `true` rather than going silent.
 */

const AMBIENT_CUE_TTL_MS = 1_000
const DEFAULT_CONTENTION_WINDOW_MS = 35
const IDB_NAME = 'hermes-browser-ambient-cues'
const IDB_STORE_NAME = 'ledgers'
const IDB_VERSION = 1
const STORAGE_KEY_PREFIX = 'hermes:browser:ambient-cues:'

type AmbientCueMessage =
  | { at: number; hidden: boolean; key: string; tabId: string; type: 'claim' }
  | { at: number; hidden: boolean; key: string; tabId: string; type: 'claim-ack' }
  | { at: number; key: string; tabId: string; type: 'owned' }

type IdBClaimResult = { at: number; outcome: 'claimed' } | { outcome: 'duplicate' } | null

interface Contender {
  at: number
  hidden: boolean
  lost: boolean
  settleEarly: () => void
}

export interface BrowserAmbientCueArbiter {
  claim: (key: string) => Promise<boolean>
  dispose: () => void
}

export interface BrowserAmbientCueOptions {
  basePath?: string
  /** Injectable browser audio playability probe for deterministic tests. */
  canPlayAudio?: () => boolean
  /** Contention window (ms) when `BroadcastChannel` arbitrates without IndexedDB. */
  contentionWindowMs?: number
  /** Interval (ms) for instant cues (`sound:*`, etc.). */
  intervalMs?: number
  /** Injectable visibility probe for deterministic tests. */
  isHidden?: () => boolean
  /** Injectable clock for deterministic tests. */
  now?: () => number
  /** TTL (ms) for `speak:*` keys. */
  speechTtlMs?: number
  /** Override tab identifier for deterministic contention tie-breaking in tests. */
  tabId?: string
}

export function ambientCueStorageKey(basePath = ''): string {
  return `${STORAGE_KEY_PREFIX}${normalizeBasePath(basePath) || '/'}`
}

function isExpired(at: number, current: number, ttl: number): boolean {
  return !Number.isFinite(at) || current - at >= ttl || at - current > ttl
}

function pruneLedger(entries: Map<string, number>, current: number, ttlFor: (key: string) => number): boolean {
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

function readStoredLedger(
  storageKey: string,
  current: number,
  ttlFor: (key: string) => number
): { entries: Map<string, number>; pruned: boolean; readable: boolean } {
  const storage = getStorage()

  if (!storage) {
    return { entries: new Map(), pruned: false, readable: false }
  }

  let raw: null | string

  try {
    raw = storage.getItem(storageKey)
  } catch {
    return { entries: new Map(), pruned: false, readable: false }
  }

  if (!raw) {
    return { entries: new Map(), pruned: false, readable: true }
  }

  try {
    const parsed = JSON.parse(raw) as unknown

    return { ...parseLedgerValue(parsed, current, ttlFor), readable: true }
  } catch {
    return { entries: new Map(), pruned: true, readable: true }
  }
}

function writeStoredLedger(storageKey: string, entries: Map<string, number>): boolean {
  const storage = getStorage()

  if (!storage) {
    return false
  }

  try {
    if (entries.size === 0) {
      storage.removeItem(storageKey)
    } else {
      storage.setItem(storageKey, JSON.stringify(Object.fromEntries(entries)))
    }

    return true
  } catch {
    return false
  }
}

function mirrorClaimToStorage(storageKey: string, key: string, at: number, ttlFor: (entryKey: string) => number): void {
  const stored = readStoredLedger(storageKey, at, ttlFor)

  if (!stored.readable) {
    return
  }

  stored.entries.set(key, at)
  writeStoredLedger(storageKey, stored.entries)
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
        const stored = readStoredLedger(scopeKey, current, ttlFor)
        let merged = false

        if (stored.readable) {
          for (const [entryKey, at] of stored.entries) {
            const existing = entries.get(entryKey)

            if (existing === undefined || at > existing) {
              entries.set(entryKey, at)
              merged = true
            }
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
    key: string,
    now: () => number,
    ttlFor: (k: string) => number
  ): Promise<IdBClaimResult> => {
    const database = await open()

    if (!database) {
      return null
    }

    const first = await runTransaction(database, scopeKey, key, now, ttlFor)

    if (first !== null) {
      return first
    }

    // Reopen once if the cached connection closed externally before the transaction started.
    if (db === database) {
      close()
    }

    const reopened = await open()

    return reopened ? runTransaction(reopened, scopeKey, key, now, ttlFor) : null
  }

  return { claim, close }
}

function peerBeatsContender(
  peer: { at: number; hidden: boolean; tabId: string },
  mine: { at: number; hidden: boolean; tabId: string }
): boolean {
  if (peer.hidden !== mine.hidden) {
    return !peer.hidden
  }

  if (peer.at !== mine.at) {
    return peer.at < mine.at
  }

  return peer.tabId < mine.tabId
}

function isAmbientCueMessage(value: unknown): value is AmbientCueMessage {
  if (!value || typeof value !== 'object') {
    return false
  }

  const candidate = value as Record<string, unknown>

  if (
    typeof candidate.key !== 'string' ||
    typeof candidate.tabId !== 'string' ||
    typeof candidate.at !== 'number' ||
    !Number.isFinite(candidate.at)
  ) {
    return false
  }

  if (candidate.type === 'owned') {
    return true
  }

  return (candidate.type === 'claim' || candidate.type === 'claim-ack') && typeof candidate.hidden === 'boolean'
}

function currentTabHidden(): boolean {
  return typeof document !== 'undefined' && document.visibilityState === 'hidden'
}

/**
 * Returns false when browser autoplay policy would leave WebAudio/media silent
 * in this tab (no prior user gesture and AudioContext starts suspended), so a
 * never-interacted tab never claims an ambient cue out from under an audible peer.
 */
function canPlayBrowserAudio(): boolean {
  if (typeof navigator === 'undefined') {
    return true
  }

  const activation = navigator.userActivation

  if (!activation || activation.hasBeenActive) {
    return true
  }

  const policy = (navigator as Navigator & { getAutoplayPolicy?: (type: string) => string }).getAutoplayPolicy?.(
    'audiocontext'
  )

  if (policy === 'allowed') {
    return true
  }

  if (policy === 'disallowed') {
    return false
  }

  if (typeof window === 'undefined') {
    return true
  }

  const AudioCtx =
    window.AudioContext || (window as Window & { webkitAudioContext?: typeof AudioContext }).webkitAudioContext

  if (typeof AudioCtx !== 'function') {
    return false
  }

  try {
    const probe = new AudioCtx()
    const running = probe.state === 'running'
    void probe.close?.().catch(() => undefined)

    return running
  } catch {
    return false
  }
}

export function createBrowserAmbientCueArbiter(options: BrowserAmbientCueOptions = {}): BrowserAmbientCueArbiter {
  const scopeKey = ambientCueStorageKey(options.basePath)
  const intervalMs = options.intervalMs ?? AMBIENT_CUE_TTL_MS
  const speechTtlMs = options.speechTtlMs ?? SPEECH_CLAIM_TTL_MS
  const canPlayAudio = options.canPlayAudio ?? canPlayBrowserAudio
  const contentionWindowMs = Math.max(0, options.contentionWindowMs ?? DEFAULT_CONTENTION_WINDOW_MS)
  const isHidden = options.isHidden ?? currentTabHidden
  const now = options.now ?? (() => Date.now())
  const tabId = options.tabId ?? randomUuid()

  const memoryClaims = new Map<string, number>()
  const pendingContenders = new Map<string, Contender>()
  const unpersistedClaims = new Set<string>()
  let channel: BroadcastChannel | null = null
  let memoryChannelTimer: ReturnType<typeof setTimeout> | null = null
  let pageHideCleanup: (() => void) | null = null

  const ttlFor = (key: string): number => (key.startsWith('speak:') ? speechTtlMs : intervalMs)

  const recordMemoryClaim = (key: string, at: number) => {
    memoryClaims.set(key, at)
  }

  const post = (target: BroadcastChannel | null, message: AmbientCueMessage) => {
    if (!target) {
      return
    }

    try {
      target.postMessage(message)
    } catch {
      // Ignore closed/restricted channel errors; claim resolution fails open.
    }
  }

  const clearMemoryChannelTimer = () => {
    if (memoryChannelTimer !== null) {
      clearTimeout(memoryChannelTimer)
      memoryChannelTimer = null
    }
  }

  const closeChannel = () => {
    clearMemoryChannelTimer()
    unpersistedClaims.clear()

    if (!channel) {
      return
    }

    const active = channel
    channel = null
    active.onmessage = null

    try {
      active.close()
    } catch {
      // Ignore already-closed channel errors.
    }
  }

  const releasePageHide = () => {
    if (pageHideCleanup) {
      pageHideCleanup()
      pageHideCleanup = null
    }
  }

  const ensurePageHideListener = () => {
    if (typeof window === 'undefined' || pageHideCleanup) {
      return
    }

    const onPageHide = () => {
      closeChannel()
      idbStore.close()
      pageHideCleanup = null
    }

    window.addEventListener('pagehide', onPageHide, { once: true })
    pageHideCleanup = () => window.removeEventListener('pagehide', onPageHide)
  }

  const idbStore = createIndexedDbLedgerStore(ensurePageHideListener)

  const maybeCloseIdleChannel = () => {
    if (unpersistedClaims.size === 0 && pendingContenders.size === 0) {
      closeChannel()
    }
  }

  const scheduleMemoryChannelCleanup = () => {
    clearMemoryChannelTimer()
    const current = now()
    pruneLedger(memoryClaims, current, ttlFor)
    let maxRemaining = 0

    for (const claimKey of unpersistedClaims) {
      const at = memoryClaims.get(claimKey)

      if (at === undefined) {
        unpersistedClaims.delete(claimKey)
        continue
      }

      const remaining = at + ttlFor(claimKey) - current

      if (remaining > maxRemaining) {
        maxRemaining = remaining
      }
    }

    if (maxRemaining <= 0) {
      unpersistedClaims.clear()
      maybeCloseIdleChannel()

      return
    }

    memoryChannelTimer = setTimeout(() => {
      memoryChannelTimer = null
      scheduleMemoryChannelCleanup()
    }, maxRemaining)
  }

  const handleMessage = (event: MessageEvent) => {
    if (!isAmbientCueMessage(event.data) || event.data.tabId === tabId) {
      return
    }

    const message = event.data
    const current = now()
    pruneLedger(memoryClaims, current, ttlFor)

    if (message.type === 'owned') {
      if (isExpired(message.at, current, ttlFor(message.key))) {
        return
      }

      recordMemoryClaim(message.key, message.at)
      const contender = pendingContenders.get(message.key)

      if (contender) {
        contender.lost = true
        contender.settleEarly()
      }

      return
    }

    const ownedAt = memoryClaims.get(message.key)

    if (ownedAt !== undefined) {
      if (message.type === 'claim') {
        post(channel, { at: ownedAt, key: message.key, tabId, type: 'owned' })
      }

      return
    }

    const contender = pendingContenders.get(message.key)

    if (!contender) {
      return
    }

    if (message.type === 'claim') {
      post(channel, {
        at: contender.at,
        hidden: contender.hidden,
        key: message.key,
        tabId,
        type: 'claim-ack'
      })
    }

    if (peerBeatsContender(message, { at: contender.at, hidden: contender.hidden, tabId })) {
      contender.lost = true
      contender.settleEarly()
    }
  }

  const ensureChannel = (): BroadcastChannel | null => {
    if (channel) {
      return channel
    }

    if (typeof BroadcastChannel !== 'function') {
      return null
    }

    try {
      const next = new BroadcastChannel(scopeKey)
      next.onmessage = handleMessage
      channel = next
      ensurePageHideListener()

      return next
    } catch {
      return null
    }
  }

  const claimWithIndexedDb = async (normalizedKey: string): Promise<boolean | null> => {
    if (!getIndexedDbFactory()) {
      return null
    }

    const result = await idbStore.claim(scopeKey, normalizedKey, now, ttlFor)

    if (!result) {
      return null
    }

    if (result.outcome === 'duplicate') {
      return false
    }

    recordMemoryClaim(normalizedKey, result.at)
    mirrorClaimToStorage(scopeKey, normalizedKey, result.at, ttlFor)

    return true
  }

  const claimWithFallback = async (normalizedKey: string): Promise<boolean> => {
    const startAt = now()
    pruneLedger(memoryClaims, startAt, ttlFor)

    if (memoryClaims.has(normalizedKey) || pendingContenders.has(normalizedKey)) {
      return false
    }

    const initial = readStoredLedger(scopeKey, startAt, ttlFor)

    if (initial.readable && initial.entries.has(normalizedKey)) {
      if (initial.pruned) {
        writeStoredLedger(scopeKey, initial.entries)
      }

      recordMemoryClaim(normalizedKey, initial.entries.get(normalizedKey)!)

      return false
    }

    const activeChannel = ensureChannel()

    if (!activeChannel) {
      if (initial.readable) {
        initial.entries.set(normalizedKey, startAt)
        writeStoredLedger(scopeKey, initial.entries)
      }

      recordMemoryClaim(normalizedKey, startAt)

      return true
    }

    const hidden = isHidden()
    let settled = false
    let timer: ReturnType<typeof setTimeout> | null = null
    let finish: () => void = () => undefined

    const contender: Contender = {
      at: startAt,
      hidden,
      lost: false,
      settleEarly: () => {
        if (settled) {
          return
        }

        settled = true

        if (timer !== null) {
          clearTimeout(timer)
          timer = null
        }

        finish()
      }
    }

    pendingContenders.set(normalizedKey, contender)

    await new Promise<void>(resolve => {
      finish = resolve
      post(activeChannel, { at: startAt, hidden, key: normalizedKey, tabId, type: 'claim' })
      timer = setTimeout(() => {
        timer = null
        settled = true
        resolve()
      }, contentionWindowMs)
    })

    pendingContenders.delete(normalizedKey)

    if (contender.lost) {
      maybeCloseIdleChannel()

      return false
    }

    const commitAt = now()
    pruneLedger(memoryClaims, commitAt, ttlFor)

    if (memoryClaims.has(normalizedKey)) {
      maybeCloseIdleChannel()

      return false
    }

    const latest = readStoredLedger(scopeKey, commitAt, ttlFor)

    if (latest.readable && latest.entries.has(normalizedKey)) {
      if (latest.pruned) {
        writeStoredLedger(scopeKey, latest.entries)
      }

      recordMemoryClaim(normalizedKey, latest.entries.get(normalizedKey)!)
      maybeCloseIdleChannel()

      return false
    }

    let persisted = false

    if (latest.readable) {
      latest.entries.set(normalizedKey, commitAt)
      persisted = writeStoredLedger(scopeKey, latest.entries)
    }

    recordMemoryClaim(normalizedKey, commitAt)
    post(activeChannel, { at: commitAt, key: normalizedKey, tabId, type: 'owned' })

    if (!persisted) {
      // Without cross-tab storage, keep listening only while unpersisted claims stay live.
      unpersistedClaims.add(normalizedKey)
      scheduleMemoryChannelCleanup()
    } else {
      maybeCloseIdleChannel()
    }

    return true
  }

  const claim = async (key: string): Promise<boolean> => {
    const normalizedKey = String(key ?? '')

    if (!canPlayAudio()) {
      return false
    }

    const current = now()
    pruneLedger(memoryClaims, current, ttlFor)

    if (memoryClaims.has(normalizedKey)) {
      return false
    }

    if (getIndexedDbFactory()) {
      const idbResult = await claimWithIndexedDb(normalizedKey)

      if (idbResult !== null) {
        return idbResult
      }
    }

    return claimWithFallback(normalizedKey)
  }

  const dispose = () => {
    for (const contender of pendingContenders.values()) {
      contender.lost = true
      contender.settleEarly()
    }

    pendingContenders.clear()
    memoryClaims.clear()
    closeChannel()
    idbStore.close()
    releasePageHide()
  }

  return { claim, dispose }
}

export function createBrowserAmbientCue(basePath: string): (key: string) => Promise<boolean> {
  return createBrowserAmbientCueArbiter({ basePath }).claim
}
