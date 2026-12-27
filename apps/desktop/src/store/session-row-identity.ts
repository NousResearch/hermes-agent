import { replaceEqualDeep } from '@tanstack/react-query'

import type { SessionInfo } from '@/hermes'
import { isSidebarSnapshotRow } from '@/store/sidebar-snapshot'

const rowKey = (row: SessionInfo) => JSON.stringify([row.connection_id ?? null, row.profile ?? null, row.id])

/** A freshly read page with every row that reads the same as before kept as the object it was. A
 *  refresh re-reads the whole page when one chat moves; only that chat's row may redraw. A saved row
 *  painted at launch is never kept: a live one must replace it even when they read the same. */
export function keepUnchangedRows(previous: readonly SessionInfo[], next: SessionInfo[]): SessionInfo[] {
  const known = new Map(previous.map(row => [rowKey(row), row]))

  return next.map(row => {
    const prior = known.get(rowKey(row))

    return prior && !isSidebarSnapshotRow(prior) && !isSidebarSnapshotRow(row) && replaceEqualDeep(prior, row) === prior
      ? prior
      : row
  })
}
