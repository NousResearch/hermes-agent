/**
 * Lower-level state for the durable stored-id status projection (HADESK-427).
 *
 * This module imports nothing but `nanostores` so `session-states.ts`,
 * `composer-status.ts`, and `composer-status-durable.ts` can all read and write
 * the same atoms without a store cycle. Holds are retained rows that must
 * survive a runtime rebind; the single expiry timer below deletes them once
 * their TTL passes, so the projection itself stays a pure function of atom
 * values (no clock, no module-state mutation inside `computed`).
 */
import { atom } from 'nanostores'

/** How long a live background row survives WITHOUT a runtime (rebind window).
 *  Long enough to bridge resume/reconnect, short enough that a crashed relay
 *  cannot leave a ghost status forever. */
export const HOLD_TTL_MS = 60_000

/** Hard cap so a pathological session list cannot pin unbounded rows. */
export const MAX_HELD_STORED_IDS = 64

/** Structural subset of a composer background row. Kept here (rather than
 *  imported from `composer-status`) to keep the store dependency one-way. */
export interface HeldBackgroundItem {
  exitCode?: number
  id: string
  output?: string
  state: 'done' | 'failed' | 'running'
  title: string
  type: 'background'
}

export interface HeldBackgroundRows {
  /** When the backend last proved these rows live (event publish time). */
  expiresAt: number
  heardAt: number
  items: HeldBackgroundItem[]
  /** Last time this hold was refreshed, for TTL capping. */
  touchedAt: number
}

/** Rows retained across a runtime rebind, keyed by STORED session id. */
export const $heldBackgroundByStoredId = atom<Record<string, HeldBackgroundRows>>({})

/** When the last `process.list` snapshot for each runtime id reported NO live
 *  (running) process. The durable stored-id projection uses this to release a
 *  held row after a rebind: a live snapshot is stronger than the retained
 *  pre-rebind row. */
export const $backgroundSettledAtByRuntime = atom<Record<string, number>>({})

let expiryTimer: ReturnType<typeof setTimeout> | null = null

/** One timer for the earliest hold expiry. It deletes every expired hold and
 *  re-arms for the next one; if no holds remain it stops. */
function scheduleExpiry(): void {
  if (expiryTimer !== null) {
    clearTimeout(expiryTimer)
    expiryTimer = null
  }

  let earliest = Infinity

  for (const held of Object.values($heldBackgroundByStoredId.get())) {
    earliest = Math.min(earliest, held.expiresAt)
  }

  if (earliest === Infinity) {
    return
  }

  expiryTimer = setTimeout(
    () => {
      expiryTimer = null

      const now = Date.now()
      const current = $heldBackgroundByStoredId.get()
      const next: Record<string, HeldBackgroundRows> = {}
      let changed = false

      for (const [storedId, held] of Object.entries(current)) {
        if (held.expiresAt <= now) {
          changed = true
        } else {
          next[storedId] = held
        }
      }

      if (changed) {
        $heldBackgroundByStoredId.set(next)
      }

      scheduleExpiry()
    },
    Math.max(0, earliest - Date.now())
  )
}

/** Insert or refresh a hold. `heardAt` is the backend publish time behind the
 *  rows (0 when a local event owns them); `touchedAt` refreshes the TTL. */
export function holdBackgroundRows(
  storedId: string,
  items: readonly HeldBackgroundItem[],
  heardAt: number,
  touchedAt = Date.now()
): void {
  if (!storedId || items.length === 0) {
    return
  }

  const current = $heldBackgroundByStoredId.get()
  const previous = current[storedId]
  const next: Record<string, HeldBackgroundRows> = {
    ...current,
    [storedId]: {
      expiresAt: touchedAt + HOLD_TTL_MS,
      heardAt: Math.max(heardAt, previous?.heardAt ?? -Infinity),
      items: items.map(item => ({ ...item })),
      touchedAt
    }
  }

  // Refresh an identical row set without regressing a newer observation.
  if (previous && previous.touchedAt > touchedAt) {
    next[storedId] = previous
  }

  while (Object.keys(next).length > MAX_HELD_STORED_IDS) {
    let oldestKey: null | string = null
    let oldestAt = Infinity

    for (const [key, held] of Object.entries(next)) {
      if (held.touchedAt < oldestAt) {
        oldestAt = held.touchedAt
        oldestKey = key
      }
    }

    if (!oldestKey) {
      break
    }

    delete next[oldestKey]
  }

  $heldBackgroundByStoredId.set(next)
  scheduleExpiry()
}

export function hasBackgroundHold(storedId: string): boolean {
  return storedId in $heldBackgroundByStoredId.get()
}

export function releaseBackgroundHold(storedId: string): void {
  const current = $heldBackgroundByStoredId.get()

  if (!(storedId in current)) {
    return
  }

  const { [storedId]: _released, ...rest } = current

  $heldBackgroundByStoredId.set(rest)
  scheduleExpiry()
}

/** Record that a runtime's live snapshot has no running rows, so a hold it
 *  previously fed can be released. Capped so idle polling cannot grow it. */
export function recordBackgroundSettled(runtimeId: string, at: number): void {
  const current = $backgroundSettledAtByRuntime.get()

  if (current[runtimeId] === at) {
    return
  }

  const next: Record<string, number> = { ...current, [runtimeId]: at }

  while (Object.keys(next).length > MAX_HELD_STORED_IDS) {
    let oldestKey: null | string = null
    let oldestAt = Infinity

    for (const [key, value] of Object.entries(next)) {
      if (value < oldestAt) {
        oldestAt = value
        oldestKey = key
      }
    }

    if (!oldestKey) {
      break
    }

    delete next[oldestKey]
  }

  $backgroundSettledAtByRuntime.set(next)
}

/** Drop a runtime's settled stamp when its state is dropped or evicted. */
export function pruneBackgroundSettled(runtimeId: string): void {
  const current = $backgroundSettledAtByRuntime.get()

  if (!(runtimeId in current)) {
    return
  }

  const { [runtimeId]: _pruned, ...rest } = current

  $backgroundSettledAtByRuntime.set(rest)
}

/** Reset every durable status cache (tests, gateway teardown, soft mode
 *  switches). Also cancels the expiry timer. */
export function clearDurableStatusState(): void {
  if (expiryTimer !== null) {
    clearTimeout(expiryTimer)
    expiryTimer = null
  }

  $heldBackgroundByStoredId.set({})
  $backgroundSettledAtByRuntime.set({})
}
