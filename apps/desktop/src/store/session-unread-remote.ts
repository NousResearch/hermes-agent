/**
 * Persisted unread flag sync (backend read-state watermark via
 * PATCH /api/sessions/{id} → the store's sessions.set_read).
 *
 * The sidebar's dot is fed by TWO sources (see session-dot-state.ts): the
 * runtime "turn finished in background" marker ($unreadFinishedSessionIds,
 * transient) and the backend's derived `unread` key (last_read_at watermark
 * vs last_active — survives restarts and is visible to every surface). This
 * module owns the WRITE side of the persisted flag: the row-level
 * "Mark as unread"/"Mark as read" toggle and the automatic clear when a
 * session is opened. The read side lives in session-dot-state.ts.
 *
 * Optimistic, then honest (AGENTS.md): paint the row immediately, PATCH the
 * backend, roll back visibly on failure. A list page already in flight when
 * we PATCH can land after the ack carrying the OLD value — the write guard
 * lets our value outrank that stale page briefly (#74570 pattern, same as
 * session-pin-sync.ts).
 *
 * NOTE: import cycle with ./session is inert — both modules only touch each
 * other's exports inside function bodies, never at module evaluation time.
 */
import { atom } from 'nanostores'

import { getApiRequestConnection } from '@/api/client'
import { type SessionInfo, setSessionUnreadRemote } from '@/hermes'

import { nextDeltaFenceTick } from './delta-refresh-watermarks'
import {
  $cronSessions,
  $messagingSessions,
  $sessions,
  ownerLookupSessionRows,
  setCronSessions,
  setMessagingSessions,
  setSessions
} from './session'

export const UNREAD_WRITE_GUARD_MS = 10_000

/** id -> the value we wrote and when. Guarded rows outrank list pages. */
type UnreadWrite = { at: number; value: boolean; pending?: boolean; owner?: string; savedAt?: number }
export const $unreadWriteGuard = atom<Map<string, UnreadWrite>>(new Map())

const ownerKey = (row: SessionInfo) => JSON.stringify([row.connection_id || getApiRequestConnection(), row.profile || 'default'])

export function guardedUnread(row: SessionInfo, entry?: UnreadWrite): boolean {
  return entry && (!entry.owner || entry.owner === ownerKey(row)) && (entry.pending || Date.now() - entry.at < UNREAD_WRITE_GUARD_MS)
    ? entry.value
    : row.unread === true
}

// Keep clicks responsive but send writes for one conversation in order. Each settled
// request hands the next one its last confirmed value, including on rejection.
const saving = new Map<string, Promise<boolean>>()

function rowFor(storedId: string) {
  // Messaging rows (telegram, …) live outside recents — resolve across every
  // slice or their unread toggle silently no-ops (#126732).
  return ownerLookupSessionRows().find(row => row.id === storedId)
}

/** True when `row` (matched by owner key + id) is currently held in a loaded sidebar slice that
 *  `markSessionUnread` patches in place. */
export function isSessionInUnreadSlices(row: SessionInfo): boolean {
  const route = ownerKey(row)

  return [$sessions.get(), $messagingSessions.get(), $cronSessions.get()].some(rows =>
    rows.some(r => r.id === row.id && ownerKey(r) === route)
  )
}

function patchUnread(row: SessionInfo, unread: boolean, owner: string): void {
  const patch = (rows: SessionInfo[]) => {
    const index = rows.findIndex(r => r.id === row.id && ownerKey(r) === owner)

    return index < 0 || rows[index].unread === unread ? rows : rows.with(index, { ...rows[index], unread })
  }

  setSessions(patch)
  setMessagingSessions(patch)
  setCronSessions(patch)
}

/** Toggle the persisted unread flag: optimistic row update, then PATCH, then
 *  roll back visibly if the write fails. No-op for runtime-only sessions (a
 *  brand-new chat with no persisted row yet — there is nothing to flag). */
export async function markSessionUnread(target: string | SessionInfo, unread: boolean): Promise<void> {
  // A Portal search or project row need not be in recents. Keep its exact write route.
  const row = typeof target === 'string' ? rowFor(target) : target

  if (!row) {
    return
  }

  const storedId = row.id
  const route = ownerKey(row)
  const key = JSON.stringify([route, storedId])
  const previous = saving.get(key)
  const settled = Promise.withResolvers<boolean>()
  saving.set(key, settled.promise)
  const guard = new Map($unreadWriteGuard.get())
  const initial = guardedUnread(row, guard.get(storedId))
  let confirmed = initial
  const entry: UnreadWrite = { at: Date.now(), value: unread, owner: route, pending: true }
  guard.set(storedId, entry)
  $unreadWriteGuard.set(guard)

  patchUnread(row, unread, route)

  try {
    // A row listed from another gateway names its owner: the write must go
    // there, not to the window's connection, whose backend may lack the profile.
    const owner = typeof target !== 'string' || row.connection_id?.trim()
      ? { connectionId: row.connection_id || undefined, profile: row.profile || 'default' }
      : row.profile

    await setSessionUnreadRemote(storedId, unread, owner, previous)
    confirmed = unread
    // Only a subsequent list page can confirm the write, not our own optimistic patch.
    if ($unreadWriteGuard.get().get(storedId) === entry) {
      // A refresh may have replaced the optimistic row while the request was in flight.
      patchUnread(row, unread, route)
      entry.savedAt = nextDeltaFenceTick()
      entry.pending = false
      entry.at = Date.now()
    }
  } catch (err) {
    confirmed = previous ? await previous : initial

    if ($unreadWriteGuard.get().get(storedId) !== entry) {
      throw err
    }

    // Roll back visibly: the backend kept the old value.
    const guard2 = new Map($unreadWriteGuard.get())
    guard2.delete(storedId)
    $unreadWriteGuard.set(guard2)
    patchUnread(row, confirmed, route)
    throw err
  } finally {
    settled.resolve(confirmed)

    if (saving.get(key) === settled.promise) {
      saving.delete(key)
    }
  }
}

/** Opening a session clears its persisted unread flag (auto-mark-read).
 *  Best-effort: a failed PATCH is healed by the next honest refresh. */
export async function clearUnreadOnOpen(storedId: string): Promise<void> {
  const row = rowFor(storedId)

  if (!row || !guardedUnread(row, $unreadWriteGuard.get().get(storedId))) {
    return
  }

  try {
    await markSessionUnread(storedId, false)
  } catch {
    // Ignore: the dot simply returns until a refresh reconciles.
  }
}

/** Only a real page started after the save can confirm it. The local stores also
 * publish optimistic edits, including clones made by a pin or rename. */
export function confirmUnreadWrites(rows: readonly SessionInfo[] | undefined, startedAt: number): void {
  const guard = $unreadWriteGuard.get()
  let next: Map<string, UnreadWrite> | undefined

  for (const [id, entry] of guard) {
    if (entry.pending || startedAt <= (entry.savedAt ?? 0)) {
      continue
    }

    const row = rows?.find(r => r.id === id && (!entry.owner || entry.owner === ownerKey(r)))

    if (Date.now() - entry.at >= UNREAD_WRITE_GUARD_MS || row?.unread === entry.value) {
      next ??= new Map(guard)
      next.delete(id)
    }
  }

  if (next) {
    $unreadWriteGuard.set(next)
  }
}
