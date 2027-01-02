import { type ArchiveRestore, undoLastArchive } from '@/store/archive-undo'
import { $focusedStoredSessionId } from '@/store/session-focus'

/**
 * The two archive chords share one source: archive the chat in FRONT, or put
 * the newest archived chat back through the ordinary unarchive path (⌘Z outside
 * text fields). Kept out of the wiring factory so its size stays readable.
 */
export function archiveSessionActions(
  archiveSession: (storedSessionId: string) => unknown,
  unarchiveSession: ArchiveRestore
) {
  return {
    archiveSelectedSession: () => {
      const sessionId = $focusedStoredSessionId.get()

      if (sessionId) {
        void archiveSession(sessionId)
      }
    },
    undoArchivedSession: () => {
      undoLastArchive(unarchiveSession)
    }
  }
}
