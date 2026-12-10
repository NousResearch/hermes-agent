import { randomUuid } from '@hermes/shared'
import { atom } from 'nanostores'

/**
 * Edit holds on local queued prompts, and the marks that say a queued prompt is being sent.
 *
 * A queued row open in an inline editor must not be sent underneath its editor: the send removes
 * the row, the editor closes, and the half-typed revision is gone. The editor is one of several
 * consumers that can drain a session's queue (a second composer on the same chat, the background
 * drain, the same two in every other window), so the hold lives here, beside the queue they all
 * share, and not in the editing hook.
 *
 * A hold names one row by its entry id, which is unique across sessions, and the editor that took
 * it (`ownerId`). Keyed by the row and not by its session, a hold stays on the row when the queue
 * is re-keyed under it. This window's holds are kept in memory and are live for as long as their
 * editor keeps them. Each is also written to localStorage under its own key, as a lease other
 * windows read: one key per row, so two editors on different rows never write the same record.
 * A lease is renewed on a heartbeat and removed when the page is torn down; one that is not
 * renewed (a crashed renderer) runs out, so it can never hold a queue for good.
 *
 * The two sides exclude each other. A drain marks the row it is about to send, and an editor is
 * not opened on a marked row; an editor holds its row, and a held row is not marked. Each side
 * writes its own record and then reads the other's, so at least one of them sees the other.
 *
 * Server-owned rows are never held here: their owner runs its own FIFO.
 */

export const QUEUE_EDIT_HOLD_KEY_PREFIX = 'hermes.desktop.composerQueueEditHold.v1.'
export const QUEUE_SUBMITTING_KEY_PREFIX = 'hermes.desktop.composerQueueSubmitting.v1.'

/** How long a lease is honored without a renewal. Longer than a minute on purpose: a hidden
 *  window's timers may be throttled to one wake a minute, and its open editor still holds. */
export const QUEUE_EDIT_HOLD_TTL_MS = 150_000

/** How often this window renews its leases and marks. */
export const QUEUE_EDIT_HOLD_HEARTBEAT_MS = 20_000

interface Lease {
  expiresAt: number
  ownerId: string
}

/** Live edit holds by entry id, each naming its owner. Changes on every acquire, release,
 *  other-window write and lease expiry, so an idle drainer subscribed to it wakes when a hold
 *  goes away. */
export const $queuedPromptEditHolds = atom<Record<string, string>>({})

export const queuedPromptEditHoldStorageKey = (entryId: string): string => `${QUEUE_EDIT_HOLD_KEY_PREFIX}${entryId}`
const submittingStorageKey = (entryId: string): string => `${QUEUE_SUBMITTING_KEY_PREFIX}${entryId}`

// This window's holds: entry id -> owner. The source of truth for them (storage may be unavailable).
const localHolds = new Map<string, string>()
// Entries this window is sending right now, and the name its marks carry in storage.
const localSubmitting = new Set<string>()
const windowId = randomUuid()
let heartbeat: ReturnType<typeof setInterval> | undefined
let expiryTimer: ReturnType<typeof setTimeout> | undefined

const storage = (): Storage | undefined => {
  try {
    return typeof window === 'undefined' ? undefined : window.localStorage
  } catch {
    return undefined
  }
}

const isLive = (lease: Lease | undefined, now: number): lease is Lease =>
  typeof lease?.ownerId === 'string' && typeof lease.expiresAt === 'number' && lease.expiresAt > now

/** The live record under `key`, read fresh. */
const readLease = (key: string, now = Date.now()): Lease | undefined => {
  try {
    const raw = storage()?.getItem(key)
    const parsed: unknown = raw ? JSON.parse(raw) : undefined

    return isLive(parsed as Lease | undefined, now) ? (parsed as Lease) : undefined
  } catch {
    return undefined
  }
}

const writeLease = (key: string, ownerId: string) => {
  try {
    storage()?.setItem(key, JSON.stringify({ expiresAt: Date.now() + QUEUE_EDIT_HOLD_TTL_MS, ownerId }))
  } catch {
    // Storage is unavailable: this window's own holds and marks still apply here, from memory.
  }
}

/** Remove the record under `key`, only while it is still `ownerId`'s: never another owner's. */
const removeLease = (key: string, ownerId: string) => {
  try {
    if (readLease(key)?.ownerId === ownerId) {
      storage()?.removeItem(key)
    }
  } catch {
    // Unavailable storage holds nothing to remove.
  }
}

/** Every stored edit lease that is live, by entry id. Expired leases are ignored rather than
 *  deleted during a scan, so a sweeping window can never remove a fresh lease written in between. */
const scanLeases = (now: number): Map<string, Lease> => {
  const live = new Map<string, Lease>()
  const store = storage()

  if (!store) {
    return live
  }

  try {
    const keys: string[] = []

    for (let index = 0; index < store.length; index += 1) {
      const key = store.key(index)

      if (key?.startsWith(QUEUE_EDIT_HOLD_KEY_PREFIX)) {
        keys.push(key)
      }
    }

    for (const key of keys) {
      const lease = readLease(key, now)

      if (lease) {
        live.set(key.slice(QUEUE_EDIT_HOLD_KEY_PREFIX.length), lease)
      }
    }
  } catch {
    // Unavailable storage: only this window's holds are known.
  }

  return live
}

/** Recompute the live set, publish it when it changed, and wake again when the next lease runs out. */
const sync = () => {
  const now = Date.now()
  const stored = scanLeases(now)
  const next: Record<string, string> = {}
  let soonest = Infinity

  for (const [entryId, ownerId] of localHolds) {
    const lease = stored.get(entryId)

    // Two windows took the row in the same instant and the other's write landed last: the stored
    // record decides, in every window alike, so exactly one of them keeps the row.
    if (lease && lease.ownerId !== ownerId) {
      localHolds.delete(entryId)
    } else {
      next[entryId] = ownerId
    }
  }

  for (const [entryId, lease] of stored) {
    if (!localHolds.has(entryId)) {
      next[entryId] = lease.ownerId
      soonest = Math.min(soonest, lease.expiresAt)
    }
  }

  const previous = $queuedPromptEditHolds.get()
  const ids = Object.keys(next)

  if (ids.length !== Object.keys(previous).length || ids.some(id => previous[id] !== next[id])) {
    $queuedPromptEditHolds.set(next)
  }

  clearTimeout(expiryTimer)
  expiryTimer = undefined

  if (Number.isFinite(soonest)) {
    // A lease that is not renewed (its window crashed) releases its row here.
    expiryTimer = setTimeout(sync, Math.max(0, soonest - now) + 1)
  }

  setHeartbeat()
}

/** Renew what this window holds and is sending. A hold another owner has since taken is not renewed. */
const renew = () => {
  for (const [entryId, ownerId] of localHolds) {
    const lease = readLease(queuedPromptEditHoldStorageKey(entryId))

    if (!lease || lease.ownerId === ownerId) {
      writeLease(queuedPromptEditHoldStorageKey(entryId), ownerId)
    }
  }

  for (const entryId of localSubmitting) {
    writeLease(submittingStorageKey(entryId), windowId)
  }

  sync()
}

function setHeartbeat() {
  const needed = localHolds.size > 0 || localSubmitting.size > 0

  if (needed && heartbeat === undefined) {
    heartbeat = setInterval(renew, QUEUE_EDIT_HOLD_HEARTBEAT_MS)
  } else if (!needed && heartbeat !== undefined) {
    clearInterval(heartbeat)
    heartbeat = undefined
  }
}

/** The owner holding this row for an edit right now, in any window; `undefined` when none does. */
export const queuedPromptEditHolder = (entryId: string): string | undefined =>
  // Storage is read fresh: another window may have taken (or released) the row since the last
  // storage event.
  localHolds.get(entryId) ?? readLease(queuedPromptEditHoldStorageKey(entryId))?.ownerId

/** Whether the row is held for an edit by anyone (or, with `exceptOwnerId`, by anyone else). */
export const queuedPromptEditHeld = (entryId: string, exceptOwnerId?: string): boolean => {
  const holder = queuedPromptEditHolder(entryId)

  return holder !== undefined && holder !== exceptOwnerId
}

/** Whether a drain, in any window, is sending this entry right now. */
export const isQueuedEntrySubmitting = (entryId: string): boolean =>
  localSubmitting.has(entryId) || readLease(submittingStorageKey(entryId)) !== undefined

/**
 * Mark an entry as being sent, just before its submit. False (and no mark) when the row is held
 * for an edit: the caller must not send it. Pair every `true` with `clearQueuedEntrySubmitting`
 * once the send has settled and an accepted entry has left the queue.
 */
export const markQueuedEntrySubmitting = (entryId: string): boolean => {
  if (queuedPromptEditHeld(entryId)) {
    return false
  }

  localSubmitting.add(entryId)
  writeLease(submittingStorageKey(entryId), windowId)

  // An editor in another window may have taken the row between the check and the mark. It reads
  // this mark after writing its lease, and this reads its lease after writing the mark: whichever
  // wrote second sees the other, and here the send gives way.
  if (queuedPromptEditHeld(entryId)) {
    clearQueuedEntrySubmitting(entryId)

    return false
  }

  setHeartbeat()

  return true
}

export const clearQueuedEntrySubmitting = (entryId: string): void => {
  if (localSubmitting.delete(entryId)) {
    removeLease(submittingStorageKey(entryId), windowId)
    setHeartbeat()
  }
}

/**
 * The next local entry a drain may send, FIFO: the first local entry, unless it is held for an
 * edit. A held head holds the queue behind it (nothing jumps it); a held later row does not hold
 * the head. Call it on the queue read inside the drain claim.
 */
export const drainableQueueHead = <T extends { id: string; serverStatus?: string }>(
  queue: readonly T[]
): T | undefined => {
  const head = queue.find(entry => !entry.serverStatus)

  return head && !queuedPromptEditHeld(head.id) ? head : undefined
}

/**
 * Take the edit hold on a row. False when another live editor already holds it, or when a drain
 * is sending it right now (an editor opened then would close as soon as the send is accepted).
 */
export const acquireQueuedPromptEditHold = (entryId: string, ownerId: string): boolean => {
  if (queuedPromptEditHeld(entryId, ownerId) || isQueuedEntrySubmitting(entryId)) {
    return false
  }

  const key = queuedPromptEditHoldStorageKey(entryId)

  localHolds.set(entryId, ownerId)
  writeLease(key, ownerId)

  // Read back what the write left. Another owner's record means its write landed after this one;
  // a send mark means a drain claimed the row in between. Either way the row is not this editor's.
  const stored = readLease(key)

  if ((stored && stored.ownerId !== ownerId) || isQueuedEntrySubmitting(entryId)) {
    localHolds.delete(entryId)
    removeLease(key, ownerId)
    sync()

    return false
  }

  sync()

  return true
}

/** Give the hold back. A no-op unless `ownerId` is the one holding the row. */
export const releaseQueuedPromptEditHold = (entryId: string, ownerId: string): void => {
  if (localHolds.get(entryId) !== ownerId) {
    return
  }

  localHolds.delete(entryId)
  removeLease(queuedPromptEditHoldStorageKey(entryId), ownerId)
  sync()
}

/** Forget this window's holds and marks and clear every stored one. */
export const resetQueuedPromptEditHoldsForTests = (): void => {
  localHolds.clear()
  localSubmitting.clear()

  const store = storage()

  if (store) {
    const keys = Array.from({ length: store.length }, (_, index) => store.key(index)).filter(
      (key): key is string =>
        Boolean(key?.startsWith(QUEUE_EDIT_HOLD_KEY_PREFIX) || key?.startsWith(QUEUE_SUBMITTING_KEY_PREFIX))
    )

    for (const key of keys) {
      store.removeItem(key)
    }
  }

  sync()
}

if (typeof window !== 'undefined') {
  // Another window took, renewed or released a hold (`key === null` is a full clear).
  window.addEventListener('storage', event => {
    if (event.key === null || event.key.startsWith(QUEUE_EDIT_HOLD_KEY_PREFIX)) {
      sync()
    }
  })

  // The page is really going away (not into the back/forward cache): its editors and sends go
  // with it, so its records go now and not at their TTL. `beforeunload` is deliberately not
  // used: that unload can still be called off, and the editor would be left open with no hold.
  window.addEventListener('pagehide', event => {
    if (event.persisted) {
      return
    }

    for (const [entryId, ownerId] of localHolds) {
      removeLease(queuedPromptEditHoldStorageKey(entryId), ownerId)
    }

    for (const entryId of localSubmitting) {
      removeLease(submittingStorageKey(entryId), windowId)
    }
  })

  // A window opened while another one already holds rows: publish those holds and arm their
  // expiry now, so this window's drains wake when they are released or run out.
  sync()
}
