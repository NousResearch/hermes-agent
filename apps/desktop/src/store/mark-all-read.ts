/**
 * The redesign's "Mark all as read". An unread dot has two sources (session-dot-state.ts). This app's
 * finish markers are cleared for every agent, hidden ones included: a hidden Bot Chat has no row to open.
 * The flag the backend stores for a chat, which "Mark as unread" sets, is cleared only for the chats the
 * sidebar lists right now (#175955), so a chat the user marked by hand keeps it while a filter, a fold, a
 * search or a hidden agent keeps it out of view. The mounted chat lists report what they show.
 */
import { computed, map } from 'nanostores'
import { useEffect, useId } from 'react'

import { translateNow } from '@/i18n/runtime'
import { sameList } from '@/lib/same-props'
import type { SessionInfo } from '@/types/hermes'

import { notifyError } from './notifications'
import { $unreadFinishedSessionIds, markAllSessionsRead } from './session'
import { $sessionDotStateById } from './session-dot-state'
import { $unreadFinishedMarkers, ackAllSessionsRead } from './session-unread'
import { $unreadWriteGuard, guardedUnread, markSessionUnread } from './session-unread-remote'

const $listedRows = map<Record<string, readonly SessionInfo[]>>({})

/** Report the rows a mounted chat list shows, including those only scrolled out of view. */
export function useListedChats(rows: readonly SessionInfo[]): void {
  const id = useId()

  useEffect(() => {
    if (!sameList($listedRows.get()[id] ?? [], rows)) {
      $listedRows.setKey(id, rows)
    }
  }, [id, rows])
  useEffect(() => () => $listedRows.setKey(id, undefined), [id])
}

const rowKey = (row: SessionInfo) => JSON.stringify([row.connection_id ?? '', row.profile || 'default', row.id])

/** The listed chats whose stored flag reads unread, each once. */
const $listedFlagged = computed([$listedRows, $unreadWriteGuard], (lists, guard) => {
  const rows = new Map(
    Object.values(lists)
      .flat()
      .map(row => [rowKey(row), row])
  )

  return [...rows.values()].filter(row => !row.provisional && guardedUnread(row, guard.get(row.id)))
})

/** Whether `markSidebarRead` has anything to clear. */
export const $hasSidebarUnread = computed(
  [$unreadFinishedSessionIds, $unreadFinishedMarkers, $listedFlagged, $sessionDotStateById],
  (finished, markers, flagged, dots) =>
    finished.length > 0 ||
    Object.values(markers).some(ids => ids.length > 0) ||
    // A chat that is running or waiting paints that state instead of its unread dot.
    flagged.some(row => (dots[row.id] ?? 'unread') === 'unread')
)

/** Resolves to the chats whose stored flag was cleared, for a list that holds its own copies. */
export async function markSidebarRead(): Promise<SessionInfo[]> {
  const flagged = $listedFlagged.get()

  markAllSessionsRead()
  ackAllSessionsRead({ includeUnloadedProfiles: true })

  // Each write clears its dot at once and puts it back when the backend refuses.
  const results = await Promise.allSettled(flagged.map(row => markSessionUnread(row, false)))
  const failed = results.find(result => result.status === 'rejected')

  if (failed) {
    notifyError(failed.reason, translateNow('sidebar.row.unreadFailed'))
  }

  return flagged.filter((_, index) => results[index].status === 'fulfilled')
}
