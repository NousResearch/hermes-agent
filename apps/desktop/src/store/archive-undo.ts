import type { SessionInfo } from '@/hermes'

/** One archived chat the user can still restore. */
export interface ArchiveUndoEntry {
  /** The row that was archived, when one was in hand: it carries the owning profile/connection. */
  row?: SessionInfo
  sessionId: string
}

// A chat archived from the sidebar hotkey or the row menu leaves the sidebar at
// once. Keep the most recent handful in memory so the Undo toast and ⌘Z can put
// them back through the ordinary unarchive path. Bounded because the toast
// lifetime is short and an unbounded list would just grow forever.
const MAX_TRACKED_ARCHIVES = 10

let entries: ArchiveUndoEntry[] = []

export function rememberArchivedSession(entry: ArchiveUndoEntry): void {
  entries = [entry, ...entries.filter(item => item.sessionId !== entry.sessionId)].slice(0, MAX_TRACKED_ARCHIVES)
}

/** Remove and return the newest tracked archive, or undefined when nothing is pending. */
export function takeLastArchivedSession(): ArchiveUndoEntry | undefined {
  const [latest] = entries
  entries = entries.slice(1)

  return latest
}

/** Drop a session's entry (already restored by another path, or its undo already ran). */
export function forgetArchivedSession(sessionId: string): void {
  entries = entries.filter(item => item.sessionId !== sessionId)
}

export type ArchiveRestore = (sessionId: string, row?: SessionInfo) => unknown

/**
 * Restore the newest archived chat through `restore` (the hook's
 * `unarchiveSession`). Returns false when nothing is pending, so an idle ⌘Z
 * can no-op without a toast.
 */
export function undoLastArchive(restore: ArchiveRestore): boolean {
  const entry = takeLastArchivedSession()

  if (!entry) {
    return false
  }

  void restore(entry.sessionId, entry.row)

  return true
}

export function resetArchiveUndoHistory(): void {
  entries = []
}
