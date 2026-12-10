/**
 * The window rows a refreshed page's row re-saves, for the transcript-order
 * merge (transcript-backfill `mergeOverlappingTail`).
 *
 * Compaction re-saves earlier messages as new stored rows: the opening prompt
 * and a request it cut mid-turn keep the original's place in the transcript
 * under a newer id, and a carried tail copy keeps the original's message uid
 * at a later place. The window may still hold the original, so a page row at a
 * window row's place, or with its message uid, under another id is the same
 * message and replaces that row instead of drawing it twice. A row the page
 * placed itself is never replaced: two page rows are two messages.
 */

function append<K>(map: Map<K, number[]>, key: K, rowId: number): void {
  map.set(key, [...(map.get(key) ?? []), rowId])
}

export interface ResavedRows {
  /** Record a window row, so the page's re-saved copy of it can find it. */
  addWindowRow(rowId: number, order: number, uid: string | undefined): void
  /** Record a page row, and return the window rows it re-saves that `isMerged` still holds. */
  addPageRow(rowId: number, order: number, uid: string | undefined, isMerged: (rowId: number) => boolean): number[]
}

export function resavedRows(): ResavedRows {
  const windowRowsAt = new Map<number, number[]>()
  const windowRowsByUid = new Map<string, number[]>()
  const placedFromPage = new Set<number>()

  return {
    addWindowRow(rowId, order, uid) {
      append(windowRowsAt, order, rowId)

      if (uid) {
        append(windowRowsByUid, uid, rowId)
      }
    },
    addPageRow(rowId, order, uid, isMerged) {
      const candidates = new Set([...(windowRowsAt.get(order) ?? []), ...((uid && windowRowsByUid.get(uid)) || [])])
      placedFromPage.add(rowId)

      return [...candidates].filter(id => id !== rowId && isMerged(id) && !placedFromPage.has(id))
    }
  }
}
