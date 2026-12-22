import { type ArchiveRestore, undoLastArchive } from '@/store/archive-undo'
import { $selectedStoredSessionId } from '@/store/session'

/**
 * The two archive chords share one source: archive the SELECTED chat, or put
 * the newest archived chat back through the ordinary unarchive path (⌘Z outside
 * text fields). Kept out of the wiring factory so its size stays readable.
 */
export function archiveSessionActions(
  archiveSession: (storedSessionId: string) => unknown,
  unarchiveSession: ArchiveRestore
) {
  return {
    archiveSelectedSession: () => {
      const sessionId = $selectedStoredSessionId.get()

      if (sessionId) {
        void archiveSession(sessionId)
      }
    },
    undoArchivedSession: () => {
      undoLastArchive(unarchiveSession)
    }
  }
}
