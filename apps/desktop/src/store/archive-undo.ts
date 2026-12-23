import { atom } from 'nanostores'

import type { SessionInfo } from '@/hermes'
import type { SessionOwnerScope } from '@/store/session-request-router'

/** Opaque, monotonic per-archive handle (see ArchiveUndoEntry.handle). */
export type ArchiveUndoHandle = number

/** One archived chat the user can still restore. */
export interface ArchiveUndoEntry {
  /** Unique handle for this archive request. The toast captures it so an older
   *  toast restores the exact row it archived, not a newer same-id copy. */
  handle: ArchiveUndoHandle
  /** The row that was archived, if one was available: its connection/profile
   *  names the copy this entry refers to. */
  row?: SessionInfo
  pin?: { id: string; index: number; scope: string; owner: SessionOwnerScope }
  sessionId: string
}

// A chat archived from the sidebar hotkey or the row action is removed from the
// list immediately. Keep the last few archived chats in memory so the Undo
// toast and the keyboard shortcut can restore them through the normal
// unarchive path. The list is bounded because toast lifetimes are short and an
// unbounded list would grow forever.
const MAX_TRACKED_ARCHIVES = 10

/** True while at least one chat is restoreable, so the native menu path can claim ⌘Z. */
export const $archiveUndoPending = atom(false)

let entries: ArchiveUndoEntry[] = []
let nextHandle = 0

function publish(): void {
  $archiveUndoPending.set(entries.length > 0)
}

/** Two backends can hold a session with the same id; only the same gateway +
 *  profile names the copy this entry archived. */
function sameOwner(a: SessionInfo | undefined, b: SessionInfo | undefined): boolean {
  const owner = (row: SessionInfo | undefined) =>
    `${row?.connection_id?.trim() ?? ''}\u0000${row?.profile?.trim() || 'default'}`

  return owner(a) === owner(b)
}

/** Track an archive and return the handle callers use to restore it. */
export function rememberArchivedSession(entry: Omit<ArchiveUndoEntry, 'handle'>): ArchiveUndoHandle {
  forgetArchivedSession(entry.sessionId, entry.row)

  const handle = ++nextHandle
  entries = [{ ...entry, handle }, ...entries].slice(0, MAX_TRACKED_ARCHIVES)
  publish()

  return handle
}

/** Remove and return the newest tracked archive, or undefined when nothing is pending. */
export function takeLastArchivedSession(): ArchiveUndoEntry | undefined {
  const [latest] = entries
  entries = entries.slice(1)
  publish()

  return latest
}

/** Drop a matching entry: the same session restored by another path, or its undo already ran.
 *  Passing the archived row retires only that gateway/profile copy. */
export function forgetArchivedSession(sessionId: string, row?: SessionInfo): void {
  entries = entries.filter(item => item.sessionId !== sessionId || !sameOwner(item.row, row))
  publish()
}

function forgetArchivedHandle(handle: ArchiveUndoHandle): void {
  entries = entries.filter(item => item.handle !== handle)
  publish()
}

export type ArchiveRestore = (sessionId: string, row?: SessionInfo, pin?: ArchiveUndoEntry['pin']) => unknown

// The toast and ⌘Z share one operation: a failed restore keeps the entry
// retryable, and a second request cannot fire while one is in flight. The lock
// belongs to the entry being undone, so a superseded operation settling late
// cannot release a newer one's claim.
let undoInFlight: ArchiveUndoEntry | undefined

/**
 * Restore `handle` through `restore` (the hook's `unarchiveSession`). Returns
 * false when the entry is gone, another undo is running, or the restore
 * reported failure — the entry stays for a retry.
 */
export async function undoArchiveEntry(handle: ArchiveUndoHandle, restore: ArchiveRestore): Promise<boolean> {
  if (undoInFlight) {
    return false
  }

  const entry = entries.find(item => item.handle === handle)

  if (!entry) {
    return false
  }

  undoInFlight = entry

  try {
    const restored = entry.pin
      ? await restore(entry.sessionId, entry.row, entry.pin)
      : await restore(entry.sessionId, entry.row)

    if (undoInFlight !== entry || restored === false) {
      return false
    }

    forgetArchivedHandle(entry.handle)

    return true
  } catch {
    return false
  } finally {
    if (undoInFlight === entry) {
      undoInFlight = undefined
    }
  }
}

/**
 * Restore the newest archived chat through `restore` (the hook's
 * `unarchiveSession`). Returns false when nothing is pending, so an idle ⌘Z
 * can no-op without a toast.
 */
export function undoLastArchive(restore: ArchiveRestore): boolean {
  const [entry] = entries

  if (!entry) {
    return false
  }

  void undoArchiveEntry(entry.handle, restore)

  return true
}

export function resetArchiveUndoHistory(): void {
  entries = []
  undoInFlight = undefined
  publish()
}
