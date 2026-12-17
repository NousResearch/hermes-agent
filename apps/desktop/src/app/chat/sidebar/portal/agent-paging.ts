import type { SessionInfo } from '@/hermes'

/** The saved connections whose recents window came back full. The sidebar list windows each
 *  connection's chats to the page size on its own, and only the window's own connection reports
 *  per-profile truncation, so a full window is the one sign another machine holds older chats: without
 *  it a remote agent's list ended at its first page with no way to page (HADESK-489). Each connection
 *  is judged against the page size its rows were last read at (`windows`), else `limit`. A bare row
 *  belongs to `owner`. */
export function fullWindowConnections(
  rows: readonly SessionInfo[],
  windows: Readonly<Record<string, number>>,
  limit: number,
  owner: null | string
): ReadonlySet<string> {
  const counts = new Map<string, number>()

  for (const row of rows) {
    const connection = row.connection_id || owner || ''
    counts.set(connection, (counts.get(connection) ?? 0) + 1)
  }

  return new Set(
    [...counts]
      .filter(([connection, count]) => count >= (windows[connection] ?? limit))
      .map(([connection]) => connection)
  )
}
