import { useStore } from '@nanostores/react'
import { useEffect } from 'react'

import { useI18n } from '@/i18n'
import { $activeConnectionId } from '@/store/connections'
import { notify } from '@/store/notifications'
import { $activeGatewayProfile } from '@/store/profile'
import { clearSessionSelection, pruneSessionSelection, registerBulkSessionActions } from '@/store/session-selection'

// How many rows of a bulk archive/delete may have their RPC in flight at once.
// Enough that a normal selection finishes in one wave, low enough that
// selecting a hundred rows doesn't open a hundred sockets against the backend.
const BULK_SESSION_CONCURRENCY = 6

/** A single-row verb: `quiet` skips its own toast, and the boolean says whether
 *  the row stuck (a failure has already rolled itself back and never rejects). */
export type SessionRowVerb = (sessionId: string, opts?: { quiet?: boolean }) => Promise<boolean>

interface BulkMessages {
  done: (count: number) => string
  failed: (count: number) => string
}

// Each id runs the SAME single-row path (optimistic eviction, tombstone,
// per-row rollback), so one failure inside a selection of twenty costs only its
// own row, and one summary toast replaces twenty.
//
// Bounded-concurrent, not sequential: each row is one request on the normal
// fetch timeout, so a serial loop over ten rows could sit for minutes against
// an alive-but-busy backend. Running rows together is only safe because the pin
// and archived-view drops (and their restores) are read-modify-writes against
// the CURRENT store value, never a snapshot held across an await.
export async function runBulkSessionAction(
  sessionIds: readonly string[],
  run: (sessionId: string) => Promise<boolean>,
  messages: BulkMessages
): Promise<void> {
  const ids = [...new Set(sessionIds)]

  if (ids.length === 0) {
    return
  }

  // Consumed up front: the rows are leaving the list, and a live selection
  // would keep offering bulk verbs for ids that are gone.
  clearSessionSelection()

  let failed = 0
  let cursor = 0

  // Worker pool: each worker claims the next id and runs it to completion. The
  // claim (`ids[cursor++]`) is synchronous, so no two workers take one id.
  const worker = async (): Promise<void> => {
    while (cursor < ids.length) {
      const id = ids[cursor++]

      if (!(await run(id))) {
        failed += 1
      }
    }
  }

  await Promise.all(Array.from({ length: Math.min(BULK_SESSION_CONCURRENCY, ids.length) }, worker))

  pruneSessionSelection(ids)

  if (failed > 0) {
    notify({ kind: 'error', message: messages.failed(failed) })

    return
  }

  notify({ durationMs: 2_000, kind: 'success', message: messages.done(ids.length) })
}

/** Publish the sidebar's bulk Archive/Delete for the selection action bar, built
 *  on the single-row verbs. A connection or profile switch drops the selection:
 *  its ids belong to rows the new scope no longer shows. */
export function useBulkSessionActions(archiveSession: SessionRowVerb, removeSession: SessionRowVerb): void {
  const copy = useI18n().t.desktop
  const scope = `${useStore($activeConnectionId) ?? ''}\0${useStore($activeGatewayProfile)}`

  useEffect(() => {
    registerBulkSessionActions({
      archive: ids =>
        runBulkSessionAction(ids, id => archiveSession(id, { quiet: true }), {
          done: copy.archivedMany,
          failed: copy.archiveFailedMany
        }),
      remove: ids =>
        runBulkSessionAction(ids, id => removeSession(id, { quiet: true }), {
          done: copy.deletedMany,
          failed: copy.deleteFailedMany
        })
    })

    return () => registerBulkSessionActions(null)
  }, [archiveSession, copy, removeSession])

  useEffect(() => clearSessionSelection(), [scope])
}
