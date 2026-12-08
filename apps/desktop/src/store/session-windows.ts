import { atom } from 'nanostores'

import type { SessionInfo } from '@/hermes'

/**
 * The recents page size each saved connection's chats were last read at, by connection id. Load
 * more raises the page size before it fetches, so a connection whose read then fails still holds
 * the rows of its last page: judged against the raised size, that full page would read as the end
 * of its chats and its Load more would vanish with older chats left unread. Only connections that
 * delivered rows move; untagged rows are the window's own connection, which pages by its own
 * per-profile flags.
 */
export const $sessionWindows = atom<Readonly<Record<string, number>>>({})

export function recordSessionWindows(rows: readonly SessionInfo[] | null | undefined, limit: number): void {
  const read = new Set((rows ?? []).map(row => row.connection_id?.trim()).filter(Boolean) as string[])

  if (read.size === 0) {
    return
  }

  const previous = $sessionWindows.get()

  if ([...read].every(connection => previous[connection] === limit)) {
    return
  }

  $sessionWindows.set({ ...previous, ...Object.fromEntries([...read].map(connection => [connection, limit])) })
}
