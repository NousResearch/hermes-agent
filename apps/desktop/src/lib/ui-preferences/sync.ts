import { isMergeableJson, parseRecord, rebaseWrite } from '../../../../shared/src/ui-preferences-merge'
import type { UiPreferencesSnapshot, UiPreferencesWrite } from '../../../electron/ui-preferences'
import { markProvisionalPreference, onPersistenceEvent, previousValueOf, provisionalPreferenceKeys } from '../storage'

import { isSharedPreferenceKey, LATE_SHARED_KEYS } from './keys'
import {
  adoptOrphanedOutboxes,
  mergePending,
  outboxTakenOver,
  type PendingChange,
  readOutbox,
  saveOutbox,
  siblingPendingKeys,
  watchOutbox
} from './outbox'

export type { UiPreferencesSnapshot, UiPreferencesWrite }

/** The host's door to the machine store: preload IPC natively, `/api/ui-preferences` in a browser. */
export interface UiPreferencesBridge {
  /** The store as read before the app mounted (native preload or Webapp boot). */
  snapshot?: null | UiPreferencesSnapshot
  read(): Promise<UiPreferencesSnapshot>
  write(payload: UiPreferencesWrite): Promise<UiPreferencesSnapshot>
  /** Pushes (native) or polls (browser) the store after another writer changed it. */
  onChanged?(callback: (snapshot: UiPreferencesSnapshot) => void): () => void
}

const FLUSH_DELAY_MS = 150
// The store generation this origin has joined (imported its own values into).
// Until then a key the store lacks is never removed here: it may be this
// client's data the store has not received yet, not a peer's deletion.
const JOINED_KEY = 'hermes:ui-preferences:generation'
const RETRY_DELAY_MS = 5000
const MAX_RETRY_DELAY_MS = 60_000

// The shared keys this window held before the app's module graph evaluated
// (`captureOwnPreferences`, run by boot.ts): this client's own data. Stores
// that persist their default the moment their module loads add keys after
// that, and a first-contact import must not offer those defaults as data, or
// a fresh browser's defaults would fill the store before the client that has
// real values (native Desktop's keybinds, themes) imports them.
let ownKeys: null | ReadonlySet<string> = null

/** Record this window's own shared keys; boot.ts calls it before anything loads. */
export function captureOwnPreferences(): void {
  const provisional = provisionalPreferenceKeys()

  ownKeys = new Set(localSharedKeys().filter(key => !provisional.has(key)))
}

/** Cache one store value here. A key the store lacks is removed only once
 *  this origin joined (`prune`), and never while its value here is
 *  provisional; a value the store has replaces a provisional one for good. */
function adopt(key: string, value: null | string, prune: boolean, live: boolean) {
  if (value === null && (!prune || provisionalPreferenceKeys().has(key))) {
    return
  }

  if (value !== null) {
    markProvisionalPreference(key, false)
  }

  const previous = readRaw(key)

  if (writeRaw(key, value) && live) {
    announce(key, previous, value)
  }
}

/** `mine`, a change made from `base`, rebased onto `current` (see ui-preferences-merge.ts);
 *  the cache takes the result, announced, when it differs from `mine`. An explicit `null`
 *  delete (e.g. Edit Models reset) is never merged back into a non-empty container. */
function rebaseLocal(
  key: string,
  base: null | string,
  current: null | string,
  mine: null | string,
  fill?: ReadonlySet<string>
): null | string {
  if (mine === null) {
    return null
  }

  const rebased = rebaseWrite(base, current, mine, fill)

  if (rebased !== mine && writeRaw(key, rebased)) {
    announce(key, mine, rebased)
  }

  return rebased
}

const generationOf = (snapshot: UiPreferencesSnapshot) => snapshot.generation ?? ''

/** True once this origin imported its values into the snapshot's generation. */
function hasJoined(snapshot: UiPreferencesSnapshot): boolean {
  return snapshot.exists && readRaw(JOINED_KEY) === generationOf(snapshot)
}

/** A late shared key the store never received: its value here is still to be imported, not pruned. */
function awaitsLateImport(key: string, snapshot: UiPreferencesSnapshot): boolean {
  return LATE_SHARED_KEYS.includes(key) && !Object.hasOwn(snapshot.values, key)
}

function localSharedKeys(): string[] {
  const keys: string[] = []

  try {
    for (let index = 0; index < window.localStorage.length; index += 1) {
      const key = window.localStorage.key(index)

      if (key && isSharedPreferenceKey(key)) {
        keys.push(key)
      }
    }
  } catch {
    // Restricted storage reads as empty.
  }

  return keys
}

function readRaw(key: string): null | string {
  try {
    return window.localStorage.getItem(key)
  } catch {
    return null
  }
}

/** Set one cached key to the store's value; true when localStorage changed. Raw on
 *  purpose: the choke point would echo it back up as a local write. */
function writeRaw(key: string, value: null | string): boolean {
  const previous = readRaw(key)

  if (previous === value) {
    return false
  }

  try {
    if (value === null) {
      window.localStorage.removeItem(key)
    } else {
      window.localStorage.setItem(key, value)
    }
  } catch {
    return false
  }

  return true
}

/**
 * Make this window's localStorage cache match the store, before any store
 * module has read it (`boot.ts` runs this ahead of the app's module graph).
 * A store that does not exist yet changes nothing (the sync seeds it from this
 * cache instead), and until this origin joined the store's generation a key
 * the store lacks is kept: the store may simply not have it yet. Every change
 * is announced, so anything already listening follows it.
 */
export function hydrateFromSnapshot(snapshot: null | undefined | UiPreferencesSnapshot): void {
  if (!snapshot?.exists) {
    return
  }

  const outbox = new Set([...readOutbox().values.keys(), ...siblingPendingKeys()])
  const prune = hasJoined(snapshot)

  for (const key of new Set([...localSharedKeys(), ...Object.keys(snapshot.values)])) {
    if (isSharedPreferenceKey(key) && !outbox.has(key)) {
      adopt(key, snapshot.values[key] ?? null, prune && !awaitsLateImport(key, snapshot), true)
    }
  }
}

/** A write the store answered "no" to (HTTP 400 / validation), as opposed to
 *  one that could not reach it; only the latter is worth retrying. */
function isRefusal(error: unknown): boolean {
  const message = error instanceof Error ? error.message : String(error)

  return /^400:|unsupported preference|unsupported value|store is full/i.test(message)
}

/**
 * Local-disk exhaustion: a full or over-quota disk (`ENOSPC`, `EDQUOT`,
 * SQLite's `SQLITE_FULL`) fails identically on every retry until space is
 * freed, so it is NOT a refusal to settle and is NOT worth an automatic
 * retry. The edits are valid — they only cannot be stored yet — so the batch
 * stays pending (and in the outbox, across a reload) and the next edit or
 * load tries again (#HADESK-916).
 */
function isDiskFullError(error: unknown): boolean {
  const message = error instanceof Error ? error.message : String(error)
  const code = error && typeof error === 'object' && 'code' in error ? String(error.code) : ''

  return /ENOSPC|EDQUOT|SQLITE_FULL|no space left on device|disk quota exceeded|disk full/i.test(`${message} ${code}`)
}

function announce(key: string, oldValue: null | string, newValue: null | string) {
  // Existing cross-window listeners (theme, translucency, haptics, persistent
  // atoms) already follow `storage` events; a same-window apply fires one too.
  window.dispatchEvent(new StorageEvent('storage', { key, newValue, oldValue }))
}

export interface UiPreferencesSyncOptions {
  /** Called once right after the store's own answer has been APPLIED here, before the first flush.
   *  Supplying it costs the host's preload fast path — `connect` reads the store itself — because
   *  that preload can predate a write a peer made while the app loaded, and a follow-up write made
   *  against it would undo that write. Boot uses it only when it has a plugin migration to publish
   *  (#167887 review). */
  onSynced?: () => void
}

/**
 * Keep this window's shared preferences and the machine store in step:
 * - first contact with a store generation (or with no store) imports this
 *   origin's existing values (`seed`: only keys the store lacks, so nothing is
 *   overwritten); until then no local key is removed for being absent there;
 * - a local change to a shared key is merged into the store per key, last
 *   write wins, debounced and retried while the store is unreachable;
 * - a change another window, tab or device made lands here live;
 * - a provisional value (a write marked `provisional`) never leaves this origin.
 */
export function startUiPreferencesSync(
  bridge: null | UiPreferencesBridge | undefined,
  options: UiPreferencesSyncOptions = {}
): () => void {
  if (!bridge) {
    return () => undefined
  }

  const known = new Map<string, null | string>()
  // Unsent changes and the cached value each was made on (kept in the outbox,
  // so a change carried over a reload or taken over from a closed tab is
  // rebased too), and what this window's stores last saw per key (read at
  // load, read again, or written): a store that never re-reads must not undo
  // the entries a newer value brought.
  const restored = readOutbox()
  const { bases: pendingBase, values: pending } = restored
  // Entries a pending write only fills where the store has none (a migration): a commit must not
  // overwrite an answer a peer saved meanwhile (#167887 review).
  const fillFields = new Map([...restored.fillFields].map(([key, fields]) => [key, new Set(fields)]))
  const loaded = new Map(localSharedKeys().map(key => [key, readRaw(key)]))
  const seen = new Map<string, null | string>()
  const seenOf = (key: string) => (seen.has(key) ? (seen.get(key) ?? null) : (loaded.get(key) ?? null))
  // Values the store refused, kept in this window until changed again.
  const refused = new Map<string, null | string>()
  let revision = -1
  let generation: null | string = null
  let flushTimer: ReturnType<typeof setTimeout> | null = null
  let stopped = false
  // Nothing is written until first contact: a write that created the store
  // ahead of the seed would make the seed see an existing store and skip the
  // rest of this window's values.
  let ready = false
  // True once this window has confirmed the store's state (either empty or an
  // applied snapshot), so `known.get(key) ?? null` is a real file-backed base.
  let storeSynced = false

  const apply = (snapshot: UiPreferencesSnapshot, { live }: { live: boolean }) => {
    // A replaced store (deleted, or corrupt and kept aside) starts a new
    // generation at a low revision: follow it rather than wait for the count.
    if (!snapshot.exists || (generationOf(snapshot) === generation && snapshot.revision < revision)) {
      return
    }

    storeSynced = true

    revision = snapshot.revision
    generation = generationOf(snapshot)
    const prune = hasJoined(snapshot)

    if (prune) {
      // Joined: this window's cache mirrors the store, so all of it is data
      // worth re-importing should the store ever be replaced.
      ownKeys = null
    }

    const siblings = siblingPendingKeys()

    for (const key of new Set([...localSharedKeys(), ...Object.keys(snapshot.values), ...known.keys()])) {
      if (!isSharedPreferenceKey(key)) {
        continue
      }

      const value = snapshot.values[key] ?? null
      known.set(key, value)

      // A change made here and not yet stored outranks an older store value,
      // rebased onto it so the store's other entries survive; so does one a
      // sibling tab has not stored yet.
      if (rebasePending(key, value)) {
        save()
      } else if (!pending.has(key) && !siblings.has(key) && !(refused.has(key) && refused.get(key) === readRaw(key))) {
        adopt(key, value, prune && !awaitsLateImport(key, snapshot), live)
      }
    }

    if (!prune && ready) {
      rejoin(snapshot)
    }
  }

  function rebasePending(key: string, current: null | string): boolean {
    if (!pending.has(key) || !pendingBase.has(key) || pendingBase.get(key) === current) {
      return false
    }

    const fill = fillFields.get(key)
    const before = parseRecord(pending.get(key) ?? null)

    pending.set(key, rebaseLocal(key, pendingBase.get(key) ?? null, current, pending.get(key) ?? null, fill))
    pendingBase.set(key, current)

    // A migrated entry the store's answer overrode is spent; one it took as written stays
    // fill-only, so a later peer answer still wins.
    if (fill) {
      const answered = parseRecord(current)

      for (const field of [...fill]) {
        if (answered && before && Object.hasOwn(answered, field) && answered[field] !== before[field]) {
          fill.delete(field)
        }
      }

      if (fill.size === 0) {
        fillFields.delete(key)
      }
    }

    return true
  }

  // Another tab took this tab's unsent changes over (this one was frozen past
  // the liveness bound) and may have sent newer ones since: drop them here,
  // never send or save them again, and follow the store instead.
  const takenOver = (): boolean => {
    if (pending.size === 0 || !outboxTakenOver()) {
      return false
    }

    pending.clear()
    pendingBase.clear()
    fillFields.clear()

    if (ready && !stopped) {
      void bridge.read().then(
        snapshot => !stopped && apply(snapshot, { live: true }),
        () => undefined
      )
    }

    return true
  }

  const save = (options: { closed?: boolean } = {}) => {
    if (!takenOver()) {
      saveOutbox(pending, {
        bases: pendingBase,
        fillFields: new Map([...fillFields].map(([key, fields]) => [key, [...fields]])),
        ...options
      })
    }
  }

  let writing = false
  let writeDelay = RETRY_DELAY_MS
  // Set when a write hit a full disk: its edits are valid but unstorable, so
  // automatic retries pause (no retry can succeed until space is freed) and
  // the batch stays pending, in the outbox, for the next edit or load.
  let diskFull = false
  // The store is known only from the host's snapshot, read before the app loaded.
  let stale = false

  const schedule = (delay: number) => {
    if (!diskFull && flushTimer === null && !writing && ready && !stopped) {
      flushTimer = setTimeout(() => void flush(), delay)
    }
  }

  /** Read the store before the first write made on the host's snapshot and rebase
   *  onto it, or a peer's write while the app loaded would be lost (a start that
   *  writes nothing keeps its single read). False when there is nothing to send
   *  now: the store is unreachable (retried like a failed write), or sync stopped. */
  const refresh = async (): Promise<boolean> => {
    writing = true

    try {
      const snapshot = await bridge.read()

      if (!stopped) {
        stale = false
        apply(snapshot, { live: true })
      }
    } catch {
      // Unreachable: retried below.
    } finally {
      writing = false
    }

    if (stale && !stopped) {
      schedule(writeDelay)
      writeDelay = Math.min(writeDelay * 2, MAX_RETRY_DELAY_MS)
    }

    return !stale && !stopped && !takenOver() && pending.size > 0
  }

  // One write in flight at a time: two independent requests could commit out
  // of order, and the older batch's later revision would win.
  const flush = async () => {
    if (flushTimer !== null) {
      clearTimeout(flushTimer)
      flushTimer = null
    }

    if (writing) {
      return
    }

    if (takenOver() || pending.size === 0 || (stale && !(await refresh()))) {
      return
    }

    const batch = new Map(pending)
    const bases: Record<string, null | string> = {}

    // Send the last store-confirmed value (`known`), never the localStorage-backed
    // `pendingBase`, so a sibling tab's unsent edit in shared localStorage is not
    // misread by the server as a deletion. Explicit `null` deletes skip rebasing.
    if (storeSynced) {
      for (const [key, value] of batch) {
        if (value !== null && isMergeableJson(value)) {
          bases[key] = known.get(key) ?? null
        }
      }
    }

    const fill = fillFieldsFor(batch)

    const payload: UiPreferencesWrite = {
      ...(Object.keys(bases).length > 0 ? { bases } : {}),
      ...(Object.keys(fill).length > 0 ? { fillFields: fill } : {}),
      values: Object.fromEntries(batch)
    }

    let retryIn = FLUSH_DELAY_MS
    writing = true

    try {
      const snapshot = await bridge.write(payload)

      settle(batch)
      writeDelay = RETRY_DELAY_MS
      apply(snapshot, { live: true })
    } catch (error) {
      if (isDiskFullError(error)) {
        // The disk is full, so the write failed locally: these edits are still
        // valid, they just cannot be stored yet. Keep them pending — a `settle`
        // here would drop them from the outbox, so freeing space and reloading
        // would lose them — and pause the backoff: `schedule` stays quiet while
        // `diskFull` is set, and the next edit or load tries again (#HADESK-916).
        diskFull = true

        if (flushTimer !== null) {
          clearTimeout(flushTimer)
          flushTimer = null
        }

        console.warn('[ui-preferences] the disk is full; keeping these preferences pending', [...batch.keys()], error)
      } else if (isRefusal(error)) {
        // The store refused this batch outright (oversized value, full store):
        // it stays in this window only, and later changes are not held behind it.
        console.warn('[ui-preferences] the machine store refused these preferences', [...batch.keys()], error)
        batch.forEach((value, key) => refused.set(key, value))
        settle(batch)
      } else {
        retryIn = writeDelay
        writeDelay = Math.min(writeDelay * 2, MAX_RETRY_DELAY_MS)
      }
    } finally {
      writing = false
    }

    if (pending.size > 0) {
      schedule(retryIn)
    }
  }

  /** The fill-only record entries this batch carries, per key. */
  const fillFieldsFor = (batch: Map<string, null | string>): Record<string, string[]> => {
    const fill: Record<string, string[]> = {}

    for (const key of batch.keys()) {
      const fields = fillFields.get(key)

      if (fields && fields.size > 0) {
        fill[key] = [...fields]
      }
    }

    return fill
  }

  const settle = (batch: Map<string, null | string>) => {
    for (const [key, value] of batch) {
      if (pending.get(key) === value) {
        // A newer edit advanced the key while this batch was in flight: it keeps its fills (and
        // its rebase) until that edit is written.
        fillFields.delete(key)
        pending.delete(key)
        pendingBase.delete(key)
      }
    }

    save()
  }

  const stopListening = onPersistenceEvent(event => {
    if (!isSharedPreferenceKey(event.key)) {
      return
    }

    if (event.op === 'read') {
      seen.set(event.key, event.value)

      return
    }

    const base = seenOf(event.key)
    seen.set(event.key, event.value)

    // A provisional value (storage.ts keeps the mark) never leaves this origin.
    if (event.provisional) {
      return
    }

    if (!pending.has(event.key) && known.has(event.key) && known.get(event.key) === event.value) {
      return
    }

    takenOver()
    const current = previousValueOf(event) ?? null
    const value = rebaseLocal(event.key, base, current, event.value)

    if (!pendingBase.has(event.key)) {
      pendingBase.set(event.key, storeSynced ? (known.get(event.key) ?? null) : current)
    }

    refused.delete(event.key)

    // A migration's write names the entries it only fills; an ordinary edit retires exactly the
    // entries it changed, leaving migrated ones fill-only.
    if (event.fillFields) {
      fillFields.set(event.key, new Set(event.fillFields))
    } else {
      const fill = fillFields.get(event.key)

      if (fill) {
        const before = parseRecord(pending.get(event.key) ?? null)
        const after = parseRecord(value)

        for (const field of [...fill]) {
          if (before?.[field] !== after?.[field]) {
            fill.delete(field)
          }
        }

        if (fill.size === 0) {
          fillFields.delete(event.key)
        }
      }
    }

    // A user edit is the retry trigger after the disk filled up.
    diskFull = false
    pending.set(event.key, value)
    store()
  })

  // A tab that closed with changes unsent left its outbox: take it over (its
  // values are already this origin's cache). This tab's own outbox stays
  // stamped as alive while it holds changes; a page going away sends at once.
  const outbox = watchOutbox({
    hasPending: () => pending.size > 0 && !stopped,
    onLeave: () => {
      save()

      if (flushTimer !== null) {
        clearTimeout(flushTimer)
        flushTimer = null
      }

      if (ready && !writing) {
        void flush()
      }
    },
    onOrphans: () => {
      takenOver()
      const adopted = adoptOrphanedOutboxes()

      for (const [key, value] of adopted.values) {
        // Two unsent changes for one key: the same merge a reload uses, so the closed tab's
        // migration stays fill-only and an explicit edit on either side still wins.
        const incoming: PendingChange = {
          base: adopted.bases.get(key) ?? null,
          fillFields: adopted.fillFields.get(key) ?? [],
          value
        }

        const merged = pending.has(key)
          ? mergePending(
              {
                base: pendingBase.get(key) ?? null,
                fillFields: [...(fillFields.get(key) ?? [])],
                value: pending.get(key) ?? null
              },
              incoming
            )
          : { fillFields: [...new Set(incoming.fillFields)], value: incoming.value }

        pending.set(key, merged.value)

        if (merged.fillFields.length > 0) {
          fillFields.set(key, new Set(merged.fillFields))
        } else {
          fillFields.delete(key)
        }

        if (adopted.bases.has(key) && !pendingBase.has(key)) {
          pendingBase.set(key, adopted.bases.get(key) ?? null)
        }

        if (storeSynced) {
          rebasePending(key, known.get(key) ?? null)
        }
      }

      store()
    },
    onReturn: () => save()
  })

  function store() {
    save()
    outbox.touch()
    schedule(FLUSH_DELAY_MS)
  }

  outbox.touch()

  // First contact with a generation: add this origin's values the store lacks.
  // An origin that already joined offers only late shared keys the store never received.
  const join = async (snapshot: UiPreferencesSnapshot) => {
    const joined = hasJoined(snapshot)
    const provisional = provisionalPreferenceKeys()

    const values = Object.fromEntries(
      localSharedKeys()
        .filter(key => (!ownKeys || ownKeys.has(key)) && !provisional.has(key))
        .filter(key => !joined || awaitsLateImport(key, snapshot))
        .map(key => [key, readRaw(key)])
    )

    // Nothing to import: an existing store is joined as it is, and no store is
    // created from nothing.
    const joinedSnapshot = Object.keys(values).length > 0 ? await bridge.write({ seed: true, values }) : snapshot

    if (joinedSnapshot.exists) {
      writeRaw(JOINED_KEY, generationOf(joinedSnapshot))
    }

    return joinedSnapshot
  }

  let joining = false
  let joinRefused = false

  // A live snapshot from a generation this origin has not joined (the store
  // was replaced while this window was open): import, then follow it.
  function rejoin(snapshot: UiPreferencesSnapshot) {
    if (joining || joinRefused || stopped) {
      return
    }

    joining = true
    join(snapshot).then(
      joinedSnapshot => {
        joining = false

        if (!stopped) {
          apply(joinedSnapshot, { live: true })
        }
      },
      error => {
        joining = false
        joinRefused = isRefusal(error) || isDiskFullError(error)
      }
    )
  }

  let connectTimer: ReturnType<typeof setTimeout> | null = null
  let connectDelay = RETRY_DELAY_MS

  const connect = (initial: null | UiPreferencesSnapshot | undefined) => {
    connectTimer = null

    void (initial ? Promise.resolve(initial) : bridge.read())
      .then(join)
      .then(snapshot => {
        if (stopped) {
          return
        }

        ready = true
        storeSynced = true
        stale = snapshot === initial
        apply(snapshot, { live: true })
        options.onSynced?.()
        schedule(FLUSH_DELAY_MS)
      })
      .catch(error => {
        if (stopped) {
          return
        }

        if (isRefusal(error) || isDiskFullError(error)) {
          // The store cannot take this origin's import (full store, or a full
          // local disk): follow it without removing anything here, and try the
          // import on next load instead of backing off against a full disk.
          joinRefused = true
          ready = true
          void bridge.read().then(
            snapshot => apply(snapshot, { live: true }),
            () => undefined
          )
          schedule(FLUSH_DELAY_MS)
        } else {
          // Unreachable store: this window keeps its cached values and local
          // changes stay pending until first contact succeeds.
          connectTimer = setTimeout(() => connect(null), connectDelay)
          connectDelay = Math.min(connectDelay * 2, MAX_RETRY_DELAY_MS)
        }
      })
  }

  // A first-contact hook (boot's plugin migration) must follow a store answer this window has
  // APPLIED, never the host's preload snapshot: that snapshot can predate a write a peer made
  // while the app loaded, and publishing against it would undo that write. With a hook to run,
  // `connect` reads the store itself and applies it before calling back.
  connect(options.onSynced ? null : bridge.snapshot)

  const stopChanges = bridge.onChanged?.(snapshot => apply(snapshot, { live: true })) ?? (() => undefined)

  return () => {
    stopped = true
    stopListening()
    stopChanges()
    outbox.stop()
    // Nothing here sends it any more: the next tab adopts what is unsent.
    save({ closed: true })

    if (flushTimer !== null) {
      clearTimeout(flushTimer)
    }

    if (connectTimer !== null) {
      clearTimeout(connectTimer)
    }
  }
}
