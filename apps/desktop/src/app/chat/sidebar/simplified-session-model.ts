import { ambientOwnerConnectionId } from '@/api/client'
import type { SessionInfo } from '@/hermes'
import { sessionPinId } from '@/store/session'

import { sessionOwnerKey } from './simplified-session-identity'

export function ambiguousSessionIds(rows: readonly SessionInfo[], ambient = ambientOwnerConnectionId()): Set<string> {
  const seen = new Map<string, string>()
  const ambiguous = new Set<string>()

  for (const row of rows) {
    const ownerKey = sessionOwnerKey(row, row.id, ambient)

    if (seen.has(row.id) && seen.get(row.id) !== ownerKey) {
      ambiguous.add(row.id)
    }

    seen.set(row.id, ownerKey)
  }

  return ambiguous
}

/** Backend pins are authoritative; a legacy bare-id hint cannot choose between owners. */
export function simplifiedPins(
  rows: readonly SessionInfo[],
  pinIds: readonly string[],
  pending: ReadonlySet<string>,
  pinOverride?: (row: SessionInfo) => boolean | undefined,
  ambient = ambientOwnerConnectionId()
) {
  const ambiguous = ambiguousSessionIds(rows, ambient)
  // Rank/containment in one pass: a pin drag re-sorts every row, so an indexOf per row is O(S × P).
  const rankById = new Map<string, number>()

  for (const [index, id] of pinIds.entries()) {
    if (!rankById.has(id)) {
      rankById.set(id, index)
    }
  }

  return (
    rows
      .filter(row => {
        const override = pinOverride?.(row)

        if (override !== undefined) {
          return override
        }

        const local = rankById.has(sessionPinId(row)) && !ambiguous.has(row.id)

        if (pending.has(row.id) || pending.has(sessionPinId(row))) {
          return local
        }

        return row.pinned === true || (row.pinned === undefined && local)
      })
      // `pinIds.length` is the sentinel that keeps every unpinned row after every pinned one.
      .sort(
        (a, b) => (rankById.get(sessionPinId(a)) ?? pinIds.length) - (rankById.get(sessionPinId(b)) ?? pinIds.length)
      )
  )
}
