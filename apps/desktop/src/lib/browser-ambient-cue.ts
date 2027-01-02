import { randomUuid } from '@hermes/shared'

import { SPEECH_CLAIM_TTL_MS } from '../../electron/event-dedupe'

import { createBrowserAmbientCueStore, isExpired, pruneLedger } from './browser-ambient-cue-store'

/**
 * Cross-tab arbiter for Webapp ambient cues (turn-end sounds and spoken replies).
 *
 * Matches Electron's `electron/event-dedupe.ts` semantics: `speak:*` keys hold
 * for `SPEECH_CLAIM_TTL_MS` (10 min), everything else keeps the 1 s window, and
 * expired entries are pruned by TTL on every claim without evicting live keys.
 *
 * Coordination ladder:
 * 1. Shared `BroadcastChannel` contention step (when available) arbitrates
 *    overlapping tabs deterministically before any backend writes, and stays
 *    registered (`committing: true`) through commit so mixed-backend tabs
 *    cannot both win. Nothing is written to persistent storage before commit,
 *    so a tab that closes mid-commit never orphans a claim.
 * 2. Atomic IndexedDB `readwrite` transaction scoped by `basePath` (no Web
 *    Locks queue) provides the durable cross-tab ledger over both
 *    HTTPS/localhost and plain-HTTP LAN origins, then mirrors committed wins
 *    to per-generation `localStorage` entries for fast-path and fallback
 *    visibility (storage backends live in `browser-ambient-cue-store.ts`).
 * 3. When IndexedDB is unavailable or fails transiently (`SecurityError` /
 *    `QuotaExceededError` / `AbortError`), commits to best-effort
 *    `localStorage` (or keeps the fallback channel open only until live
 *    unpersisted claims expire).
 * 4. If IndexedDB, `BroadcastChannel`, and `localStorage` are all unavailable,
 *    falls back to per-tab in-memory deduplication so a single tab always fails
 *    open to `true` rather than going silent.
 */

const AMBIENT_CUE_TTL_MS = 1_000
const DEFAULT_CONTENTION_WINDOW_MS = 35

type AmbientCueMessage =
  | { at: number; committing?: boolean; hidden: boolean; key: string; tabId: string; type: 'claim' }
  | { at: number; committing?: boolean; hidden: boolean; key: string; tabId: string; type: 'claim-ack' }
  | { at: number; key: string; tabId: string; type: 'owned' }

interface Contender {
  at: number
  committing: boolean
  deferred: boolean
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

function peerBeatsContender(
  peer: { at: number; committing?: boolean; hidden: boolean; tabId: string },
  mine: { at: number; committing?: boolean; hidden: boolean; tabId: string }
): boolean {
  const peerCommitting = Boolean(peer.committing)
  const mineCommitting = Boolean(mine.committing)

  if (peerCommitting !== mineCommitting) {
    return peerCommitting
  }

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

  return (
    (candidate.type === 'claim' || candidate.type === 'claim-ack') &&
    typeof candidate.hidden === 'boolean' &&
    (candidate.committing === undefined || typeof candidate.committing === 'boolean')
  )
}

function currentTabHidden(): boolean {
  return typeof document !== 'undefined' && document.visibilityState === 'hidden'
}

export function createBrowserAmbientCueArbiter(options: BrowserAmbientCueOptions = {}): BrowserAmbientCueArbiter {
  const intervalMs = options.intervalMs ?? AMBIENT_CUE_TTL_MS
  const speechTtlMs = options.speechTtlMs ?? SPEECH_CLAIM_TTL_MS
  const contentionWindowMs = Math.max(0, options.contentionWindowMs ?? DEFAULT_CONTENTION_WINDOW_MS)
  const isHidden = options.isHidden ?? currentTabHidden
  const now = options.now ?? (() => Date.now())
  const tabId = options.tabId ?? randomUuid()

  const memoryClaims = new Map<string, number>()
  const pendingContenders = new Map<string, Contender>()
  const unpersistedClaims = new Set<string>()
  let channel: BroadcastChannel | null = null
  let disposed = false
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
      claimStore.close()
      pageHideCleanup = null
    }

    window.addEventListener('pagehide', onPageHide, { once: true })
    pageHideCleanup = () => window.removeEventListener('pagehide', onPageHide)
  }

  const claimStore = createBrowserAmbientCueStore({
    basePath: options.basePath,
    now,
    onOpenLifecycle: ensurePageHideListener,
    ttlFor
  })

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

    if (!contender || contender.deferred) {
      return
    }

    if (message.type === 'claim') {
      post(channel, {
        at: contender.at,
        committing: contender.committing,
        hidden: contender.hidden,
        key: message.key,
        tabId,
        type: 'claim-ack'
      })
    }

    if (
      !contender.committing &&
      peerBeatsContender(message, {
        at: contender.at,
        committing: contender.committing,
        hidden: contender.hidden,
        tabId
      })
    ) {
      // Defer instead of returning false before a peer actually commits, so an already-waiting
      // peer can retry and take over if the favored/committing tab closes before commit.
      contender.deferred = true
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
      const next = new BroadcastChannel(claimStore.scopeKey)
      next.onmessage = handleMessage
      channel = next
      ensurePageHideListener()

      return next
    } catch {
      return null
    }
  }

  const contendOnChannel = async (
    normalizedKey: string,
    startAt: number
  ): Promise<{ activeChannel: BroadcastChannel; contender: Contender } | 'lost' | 'no-channel'> => {
    const activeChannel = ensureChannel()

    if (!activeChannel) {
      return 'no-channel'
    }

    const hidden = isHidden()
    let settled = false
    let timer: ReturnType<typeof setTimeout> | null = null
    let finish: () => void = () => undefined

    const contender: Contender = {
      at: startAt,
      committing: false,
      deferred: false,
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
    const maxWaitMs = ttlFor(normalizedKey)
    let waitedMs = 0

    for (let round = 0; !disposed; round += 1) {
      if (round > 0) {
        const retryAt = now()

        if (retryAt - startAt >= maxWaitMs || waitedMs >= maxWaitMs) {
          break
        }

        pruneLedger(memoryClaims, retryAt, ttlFor)

        if (memoryClaims.has(normalizedKey)) {
          pendingContenders.delete(normalizedKey)
          maybeCloseIdleChannel()

          return 'lost'
        }

        const stored = claimStore.readStorage(normalizedKey, retryAt)

        if (stored.found) {
          recordMemoryClaim(normalizedKey, stored.at)
          pendingContenders.delete(normalizedKey)
          maybeCloseIdleChannel()

          return 'lost'
        }

        contender.at = retryAt
        contender.deferred = false
        contender.hidden = isHidden()
      }

      settled = false

      await new Promise<void>(resolve => {
        finish = resolve
        post(activeChannel, {
          at: contender.at,
          hidden: contender.hidden,
          key: normalizedKey,
          tabId,
          type: 'claim'
        })
        timer = setTimeout(() => {
          timer = null
          settled = true
          resolve()
        }, contentionWindowMs)
      })

      if (contender.lost || disposed) {
        pendingContenders.delete(normalizedKey)
        maybeCloseIdleChannel()

        return 'lost'
      }

      if (!contender.deferred) {
        contender.committing = true

        return { activeChannel, contender }
      }

      waitedMs += Math.max(1, contentionWindowMs)
    }

    pendingContenders.delete(normalizedKey)
    maybeCloseIdleChannel()

    return 'lost'
  }

  const commitWithIndexedDb = async (
    normalizedKey: string,
    activeChannel: BroadcastChannel | null,
    contender: Contender | null
  ): Promise<boolean | null> => {
    const pending = claimStore.claimIndexedDb(normalizedKey)

    if (!pending) {
      return null
    }

    const result = await pending

    if (!result) {
      return null
    }

    if (result.outcome === 'duplicate' || disposed || contender?.lost || memoryClaims.has(normalizedKey)) {
      return false
    }

    // Only publish to localStorage after tx.oncomplete, under a per-cue key so unrelated
    // claims in other renderer processes cannot clobber this entry with a stale snapshot.
    const commitNow = now()
    const postCommit = claimStore.readStorage(normalizedKey, commitNow)

    if (postCommit.found) {
      recordMemoryClaim(normalizedKey, postCommit.at)

      return false
    }

    const mirrored = postCommit.readable && claimStore.writeStorage(normalizedKey, result.at, commitNow)

    recordMemoryClaim(normalizedKey, result.at)
    post(activeChannel, { at: result.at, key: normalizedKey, tabId, type: 'owned' })

    if (!mirrored && activeChannel) {
      // Without a localStorage mirror, keep listening only until live unmirrored claims expire
      // so a later peer whose IndexedDB fails still receives `owned`.
      unpersistedClaims.add(normalizedKey)
      scheduleMemoryChannelCleanup()
    }

    return true
  }

  const commitWithFallback = (
    normalizedKey: string,
    activeChannel: BroadcastChannel | null,
    contender: Contender | null
  ): boolean => {
    const commitAt = now()
    pruneLedger(memoryClaims, commitAt, ttlFor)

    if (disposed || contender?.lost || memoryClaims.has(normalizedKey)) {
      return false
    }

    const latest = claimStore.readStorage(normalizedKey, commitAt)

    if (latest.found) {
      recordMemoryClaim(normalizedKey, latest.at)

      return false
    }

    const persisted = latest.readable && claimStore.writeStorage(normalizedKey, commitAt, commitAt)

    recordMemoryClaim(normalizedKey, commitAt)
    post(activeChannel, { at: commitAt, key: normalizedKey, tabId, type: 'owned' })

    if (!persisted && activeChannel) {
      // Without cross-tab storage, keep listening only while unpersisted claims stay live.
      unpersistedClaims.add(normalizedKey)
      scheduleMemoryChannelCleanup()
    }

    return true
  }

  const claim = async (key: string): Promise<boolean> => {
    if (disposed) {
      return false
    }

    const normalizedKey = String(key ?? '')
    const startAt = now()
    pruneLedger(memoryClaims, startAt, ttlFor)

    if (memoryClaims.has(normalizedKey) || pendingContenders.has(normalizedKey)) {
      return false
    }

    const initial = claimStore.readStorage(normalizedKey, startAt)

    if (initial.found) {
      recordMemoryClaim(normalizedKey, initial.at)

      return false
    }

    const arbitration = await contendOnChannel(normalizedKey, startAt)

    if (arbitration === 'lost') {
      return false
    }

    const activeChannel = arbitration === 'no-channel' ? null : arbitration.activeChannel
    const contender = arbitration === 'no-channel' ? null : arbitration.contender

    try {
      const idbResult = await commitWithIndexedDb(normalizedKey, activeChannel, contender)

      if (idbResult !== null) {
        return idbResult
      }

      return commitWithFallback(normalizedKey, activeChannel, contender)
    } finally {
      if (contender) {
        pendingContenders.delete(normalizedKey)
        maybeCloseIdleChannel()
      }
    }
  }

  const dispose = () => {
    disposed = true

    for (const contender of pendingContenders.values()) {
      contender.lost = true
      contender.settleEarly()
    }

    pendingContenders.clear()
    memoryClaims.clear()
    closeChannel()
    claimStore.close()
    releasePageHide()
  }

  return { claim, dispose }
}

export function createBrowserAmbientCue(basePath: string): (key: string) => Promise<boolean> {
  return createBrowserAmbientCueArbiter({ basePath }).claim
}
