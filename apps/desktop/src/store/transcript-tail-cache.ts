import type { ChatMessage } from '@/lib/chat-messages'
import { withStringText, withUniqueToolCallIdsWithinMessage } from '@/lib/chat-messages'

// ── Durable transcript-tail cache (#89206 "feels instant" layer) ────────────
// The in-memory warm cache (sessionStateByRuntimeIdRef) makes same-window
// re-opens instant, but dies with the window — so every app launch, backend
// reap, or profile respawn pays a full network round-trip before ANYTHING
// paints, and on a cold multi-profile boot that round-trip sits behind a
// backend spawn. This cache persists a bounded tail of each stored session's
// transcript in localStorage: a wake paints the cached tail at ~0ms, the
// paint-first hydration completes immediately, and the REST prefetch /
// runtime resume reconcile the authoritative transcript when they land
// (the existing reconcilers already treat painted content as "previous").
//
// Scope and bounds:
//   - TAIL ONLY (last TAIL_MESSAGES), size-capped per entry. Keep the largest
//     suffix of whole messages that fits; skip the save if even the newest
//     message alone cannot fit (never truncate a message mid-parts).
//   - Oldest saves evicted by total storage footprint and entry count; corrupt entries self-evict.
//   - Same trust domain as state.db on the same disk — no new exposure.
//   - Keyed by stored session id (durable identity), never runtime id,
//     SCOPED by the owning {connectionId, profile} (#94828). Stored ids are
//     only unique WITHIN one profile's state.db, and localStorage survives
//     profile switches in the same window: an unscoped key let profile A's
//     tail be painted against profile B's backend, which then retried a
//     session id that does not exist there ("session not found") on every
//     wake. The scope is the REQUEST scope the resume path passes (always a
//     named profile); the in-memory twin (transcript-tail.ts) keys by the
//     resolved owner instead and the two are never cross-read. Entries
//     persisted before scoping shipped (v1,
//     bare-id keys) carry no owner and are unreachable by construction —
//     they are swept once per window so a stale tail can never paint again.

const PREFIX = 'hermes.transcript-tail.v2:'
const LEGACY_ROOT = 'hermes.transcript-tail.v1'
const INDEX_KEY = 'hermes.transcript-tail.v2-index'
const TAIL_MESSAGES = 40
// Preserve the existing serialized-string limit (UTF-16 code units).
const MAX_ENTRY_LENGTH = 256 * 1024
const MAX_ENTRIES = 50
// The entire origin also stores drafts and send journals. Budget this display
// cache conservatively, in key + value UTF-16 code units including its index.
const MAX_TOTAL_LENGTH = 1536 * 1024

/** Owning scope of an entry — same shape the REST layer threads through
 *  `getLatestSessionMessages(id, scope)` and the in-memory twin stores in
 *  each TranscriptTailState. */
export type TranscriptTailScope =
  | null
  | string
  | {
      connectionId?: null | string
      profile?: null | string
    }

interface CacheEntry {
  messages: ChatMessage[]
  savedAt: number
}

let legacyPurged = false

/** One-time sweep of pre-scoping v1 entries (#94828): a bare-id key cannot
 *  be attributed to a profile, so it must never paint again. Best effort —
 *  worst case a stale entry lingers unread until quota eviction. */
function purgeLegacyV1(store: Storage): void {
  if (legacyPurged) {
    return
  }

  try {
    const doomed: string[] = []

    for (let index = 0; index < store.length; index += 1) {
      const key = store.key(index)

      if (key && key.startsWith(LEGACY_ROOT)) {
        doomed.push(key)
      }
    }

    for (const key of doomed) {
      store.removeItem(key)
    }

    // Only latch on a completed sweep: a mid-sweep throw retries on the next
    // storage() touch instead of leaving a partial purge latched for the
    // window's lifetime.
    legacyPurged = true
  } catch {
    // best effort
  }
}

function storage(): Storage | null {
  try {
    const store = window.localStorage

    purgeLegacyV1(store)

    return store
  } catch {
    return null
  }
}

function normalizedScope(scope?: TranscriptTailScope): { connectionId: string; profile: string } | null {
  if (typeof scope === 'string') {
    return { connectionId: '', profile: scope.trim() || 'default' }
  }

  if (!scope) {
    return null
  }

  return {
    connectionId: String(scope.connectionId ?? '').trim(),
    profile: String(scope.profile ?? '').trim() || 'default'
  }
}

/** True when two REST transcript scopes normalize to the same backend entry. */
export function sameTranscriptScope(a: TranscriptTailScope | undefined, b: TranscriptTailScope | undefined): boolean {
  return JSON.stringify(normalizedScope(a)) === JSON.stringify(normalizedScope(b))
}

/** Index identity of an entry: the bare stored id (legacy/unscoped callers)
 *  or the JSON [connectionId, profile, storedId] composite. */
function entrySuffix(storedSessionId: string, scope?: TranscriptTailScope): string {
  const scoped = normalizedScope(scope)

  return scoped ? JSON.stringify([scoped.connectionId, scoped.profile, storedSessionId]) : storedSessionId
}

function readIndex(store: Storage): string[] {
  try {
    const raw = store.getItem(INDEX_KEY)
    const parsed = raw ? JSON.parse(raw) : []

    return Array.isArray(parsed) ? parsed.filter(id => typeof id === 'string') : []
  } catch {
    return []
  }
}

function writeIndex(store: Storage, ids: string[]): void {
  try {
    store.setItem(INDEX_KEY, JSON.stringify(ids))
  } catch {
    // Quota — drop the index; entries become orphaned and are rewritten lazily.
  }
}

/** Include actual stored keys, not just the best-effort index: a failed
 * index write can leave a tail that still uses storage after a restart. */
function storedTailKeys(store: Storage): string[] {
  const keys: string[] = []

  for (let i = 0; i < store.length; i += 1) {
    const key = store.key(i)

    if (key?.startsWith(PREFIX)) {
      keys.push(key)
    }
  }

  return keys
}

function indexEntryLength(suffix: string): number {
  return JSON.stringify(suffix).length + 1 // trailing comma, except for the final entry
}

function persistTail(store: Storage, suffix: string, serialized: string): void {
  const key = PREFIX + suffix
  // One extra code unit for the array brackets after charging each entry a comma.
  const footprint = key.length + serialized.length + indexEntryLength(suffix) + INDEX_KEY.length + 1

  if (footprint > MAX_TOTAL_LENGTH) {
    return
  }

  const lengths = new Map<string, number>()
  let total = footprint

  for (const existing of storedTailKeys(store)) {
    if (existing !== key) {
      const id = existing.slice(PREFIX.length)
      const length = existing.length + (store.getItem(existing)?.length ?? 0) + indexEntryLength(id)
      lengths.set(id, length)
      total += length
    }
  }

  const indexed = new Set(readIndex(store).filter(id => lengths.has(id)))
  // Unindexed tails have no reliable recency; evict them before indexed ones.
  const unindexed = Array.from(lengths.keys()).filter(id => !indexed.has(id))
  const oldestFirst = [...unindexed, ...indexed]
  let evictCount = 0

  for (const id of oldestFirst) {
    if (total <= MAX_TOTAL_LENGTH && lengths.size + 1 - evictCount <= MAX_ENTRIES) {
      break
    }

    store.removeItem(PREFIX + id)
    total -= lengths.get(id) ?? 0
    evictCount += 1
  }

  store.setItem(key, serialized)
  writeIndex(store, [...oldestFirst.slice(evictCount), suffix])
}

/** Keep fitting tails on the single-serialization path; search only oversized
 *  tails so retaining more history doesn't multiply normal save work. */
function serializeLargestTail(messages: ChatMessage[], savedAt: number): string | null {
  const bounded = messages.slice(-TAIL_MESSAGES)

  try {
    const full = JSON.stringify({ messages: bounded, savedAt } satisfies CacheEntry)

    if (full.length <= MAX_ENTRY_LENGTH) {
      return full
    }

    let low = 1
    let high = bounded.length - 1
    let best: string | null = null

    while (low <= high) {
      const count = Math.floor((low + high) / 2)
      const serialized = JSON.stringify({ messages: bounded.slice(-count), savedAt } satisfies CacheEntry)

      if (serialized.length <= MAX_ENTRY_LENGTH) {
        best = serialized
        low = count + 1
      } else {
        high = count - 1
      }
    }

    return best
  } catch {
    return null // Non-serializable live parts must not break session resume.
  }
}

/** Persist the tail of a session's transcript. No-op on empty/oversized.
 *  Pass the session's owning scope ({connectionId, profile}, or just the
 *  profile name) so the entry can only ever be read against that backend. */
export function saveTranscriptTail(
  storedSessionId: string,
  messages: ChatMessage[],
  scope?: TranscriptTailScope
): void {
  const id = (storedSessionId ?? '').trim()
  const store = storage()

  if (!store || !id || !Array.isArray(messages) || messages.length === 0) {
    return
  }

  const serialized = serializeLargestTail(messages, Date.now())

  if (!serialized) {
    return
  }

  const suffix = entrySuffix(id, scope)

  try {
    persistTail(store, suffix, serialized)
  } catch {
    // Quota exceeded — evict everything and retry once (small cache >> stale cache).
    try {
      clearTranscriptTails()
      persistTail(store, suffix, serialized)
    } catch {
      // Storage genuinely unavailable; instant paint just won't happen.
    }
  }
}

/** Cached tail for a stored session, or null. Corrupt entries self-evict.
 *  Only entries saved under the SAME owning scope are returned (#94828). */
export function loadTranscriptTail(storedSessionId: string, scope?: TranscriptTailScope): ChatMessage[] | null {
  const id = (storedSessionId ?? '').trim()
  const store = storage()

  if (!store || !id) {
    return null
  }

  let raw: null | string = null

  try {
    raw = store.getItem(PREFIX + entrySuffix(id, scope))
  } catch {
    return null
  }

  if (!raw) {
    return null
  }

  try {
    const parsed = JSON.parse(raw) as CacheEntry

    if (!parsed || !Array.isArray(parsed.messages) || parsed.messages.length === 0) {
      throw new Error('empty')
    }

    // Repair, don't just trust: a tail persisted by an older build (or by a
    // producer bug) can carry two `tool-call` parts with one `toolCallId`
    // inside a single message. This path paints DIRECTLY into the view, and a
    // poisoned entry is re-read identically on every launch — the "one pane
    // permanently broken" shape of #87857. Renaming at read keeps already-
    // affected installs from crash-looping forever on upgraded builds.
    // The same read makes every text and reasoning part's `text` a string.
    return parsed.messages.map(message => {
      const unique = withUniqueToolCallIdsWithinMessage(message)
      const parts = withStringText(unique.parts)

      return parts === unique.parts ? unique : { ...unique, parts }
    })
  } catch {
    try {
      store.removeItem(PREFIX + entrySuffix(id, scope))
    } catch {
      // best effort
    }

    return null
  }
}

/** Drop one session's cached tail (session deleted / cache poisoned). With a
 *  scope, only that scope's entry is dropped — other backends' tails for the
 *  same stored id stay intact. */
export function dropTranscriptTail(storedSessionId: string, scope?: TranscriptTailScope): void {
  const id = (storedSessionId ?? '').trim()
  const store = storage()

  if (!store || !id) {
    return
  }

  try {
    const suffix = entrySuffix(id, scope)

    store.removeItem(PREFIX + suffix)
    writeIndex(
      store,
      readIndex(store).filter(entry => entry !== suffix)
    )
  } catch {
    // best effort
  }
}

/** Drop EVERY scope's entry for a stored id. Delete-path only: the save-path
 *  scope (ownerRoute) and the delete-path scope (the removed row's
 *  connection_id) are derived from different sources, so a shape drift
 *  between them would orphan the entry until LRU eviction (#94914 review,
 *  defect 1). A DELETED stored id cannot be legitimately reused, so sweeping
 *  all scopes is safe there — but never on the failed-resume path, where a
 *  same-id twin in another profile must keep its own tail. */
export function dropTranscriptTailEverywhere(storedSessionId: string): void {
  const id = (storedSessionId ?? '').trim()
  const store = storage()

  if (!store || !id) {
    return
  }

  try {
    const namesId = (entry: string): boolean => {
      if (entry === id) {
        return true
      }

      if (!entry.startsWith('[')) {
        return false
      }

      try {
        const parsed = JSON.parse(entry)

        return Array.isArray(parsed) && parsed[2] === id
      } catch {
        return false
      }
    }

    const index = readIndex(store)
    // The index write is best-effort (quota): an entry can exist under PREFIX
    // while missing from the index. Sweep the stored keys too, or a deleted
    // session's tail stays readable through both storage and loadTranscriptTail().
    const entries = new Set(index)

    for (const key of storedTailKeys(store)) {
      entries.add(key.slice(PREFIX.length))
    }

    for (const entry of entries) {
      if (namesId(entry)) {
        store.removeItem(PREFIX + entry)
      }
    }

    writeIndex(
      store,
      index.filter(entry => !namesId(entry))
    )
  } catch {
    // best effort
  }
}

/** Re-key every cached tail owned by `oldProfile` under `newProfile` (profile
 *  rename; the sessions still exist, only their owner's name changed). Entries
 *  stay unreachable under the old name by construction, so without this a
 *  rename costs a cold paint for every open chat. Only on the machine it was renamed on. Best effort. */
export function migrateTranscriptTailsForProfile(oldProfile: string, newProfile: string, machine = 'local'): void {
  const store = storage()
  const from = oldProfile.trim() || 'default'
  const to = newProfile.trim() || 'default'

  if (!store || from === to) {
    return
  }

  const ids = readIndex(store)

  for (const [position, suffix] of ids.entries()) {
    let parsed: unknown

    try {
      parsed = JSON.parse(suffix)
    } catch {
      continue // bare-id legacy suffix: carries no owner
    }

    if (!Array.isArray(parsed) || parsed.length !== 3 || parsed[1] !== from) {
      continue
    }

    const [connectionId, , storedId] = parsed as [string, string, string]

    // A same-named profile on another connection was not renamed.
    if ((String(connectionId ?? '').trim() || 'local') !== machine) {
      continue
    }

    const next = JSON.stringify([connectionId, to, storedId])

    try {
      const raw = store.getItem(PREFIX + suffix)

      if (raw !== null) {
        store.setItem(PREFIX + next, raw)
      }

      store.removeItem(PREFIX + suffix)
      ids[position] = next
    } catch {
      // best effort
    }
  }

  writeIndex(store, ids)
}

/** Wipe the whole cache (connection/mode re-home, quota recovery). */
export function clearTranscriptTails(): void {
  const store = storage()

  if (!store) {
    return
  }

  try {
    for (const key of storedTailKeys(store)) {
      store.removeItem(key)
    }

    store.removeItem(INDEX_KEY)
  } catch {
    // best effort
  }
}
