import { atom } from 'nanostores'

import type { SessionInfo } from '@/hermes'

/**
 * The recents page size each saved connection's chats were last read at, by connection id. Load
 * more raises the page size before it fetches, so a connection whose read then fails still holds
 * the rows of its last page: judged against the raised size, that full page would read as the end
 * of its chats and its Load more would vanish with older chats left unread. A connection moves only
 * when it delivered rows and none of its profiles failed: a failed profile keeps its last page's
 * rows, so the connection is still only as deep as that page. An error without a connection is
 * `owner`'s. Untagged rows are the window's own connection, which pages by its own per-profile flags.
 */
export const $sessionWindows = atom<Readonly<Record<string, number>>>({})

export function recordSessionWindows(
  rows: readonly SessionInfo[] | null | undefined,
  limit: number,
  errors: ReadonlyArray<{ connection_id?: string; profile?: string }> = [],
  owner: null | string = null
): void {
  const partial = new Set(errors.filter(error => error.profile).map(error => error.connection_id?.trim() || owner))

  const read = new Set(
    (rows ?? [])
      .map(row => row.connection_id?.trim() ?? '')
      .filter(connection => connection && !partial.has(connection))
  )

  if (read.size === 0) {
    return
  }

  const previous = $sessionWindows.get()

  if ([...read].every(connection => previous[connection] === limit)) {
    return
  }

  $sessionWindows.set({ ...previous, ...Object.fromEntries([...read].map(connection => [connection, limit])) })
}
