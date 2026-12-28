/**
 * "Mark all as read", for every surface that offers it. An unread dot has two sources
 * (session-dot-state.ts): this app's finish markers, and the flag the backend stores for a chat, which
 * "Mark as unread" sets. The button shows while either paints a dot, and the action clears both (#175955).
 */
import { computed } from 'nanostores'

import { translateNow } from '@/i18n/runtime'
import type { SessionInfo } from '@/types/hermes'

import { notifyError } from './notifications'
import { $portalNonExplicitShelfSessions, $portalProjectSessions } from './portal-projects'
import { $portalNoProjectPreviewSessions } from './portal-projects-carried'
import {
  $cronSessions,
  $messagingSessions,
  $sessions,
  $unreadFinishedSessionIds,
  markAllSessionsRead
} from './session'
import { $sessionDotStateById } from './session-dot-state'
import { $unreadFinishedMarkers, ackAllSessionsRead, type AckAllSessionsReadOptions } from './session-unread'
import { $unreadWriteGuard, guardedUnread, markSessionUnread } from './session-unread-remote'

const rowKey = (row: SessionInfo) => JSON.stringify([row.connection_id ?? '', row.profile || 'default', row.id])

/** The listed chats whose stored flag reads unread, each once. A project's older chats are not in recents. */
const $flaggedUnreadRows = computed(
  [
    $portalNoProjectPreviewSessions,
    $portalProjectSessions,
    $portalNonExplicitShelfSessions,
    $cronSessions,
    $messagingSessions,
    $sessions,
    $unreadWriteGuard
  ],
  (previews, projects, shelf, cron, messaging, sessions, guard) => {
    const listed = [
      ...Object.values(previews).flat(),
      ...Object.values(projects).flatMap(entry => [...(entry.shelfSessions ?? []), ...(entry.sessions ?? [])]),
      ...Object.values(shelf).flat(),
      ...cron,
      ...messaging,
      ...sessions
    ]

    // The later copy wins, as in the sidebar: a loaded row is fresher than its project page's.
    const rows = new Map(listed.map(row => [rowKey(row), row]))

    return [...rows.values()].filter(row => !row.hidden && !row.archived && guardedUnread(row, guard.get(row.id)))
  }
)

/** Whether a listed chat shows an unread dot that `markAllChatsRead` would clear. */
export const $hasUnreadChats = computed(
  [$unreadFinishedSessionIds, $unreadFinishedMarkers, $flaggedUnreadRows, $sessionDotStateById],
  (finished, markers, flagged, dots) =>
    finished.length > 0 ||
    Object.values(markers).some(ids => ids.length > 0) ||
    // A chat that is running or waiting paints that state instead of its unread dot.
    flagged.some(row => (dots[row.id] ?? 'unread') === 'unread')
)

export async function markAllChatsRead(options?: AckAllSessionsReadOptions): Promise<void> {
  const flagged = $flaggedUnreadRows.get()

  markAllSessionsRead()
  // The persisted markers too, or the next list refresh repaints every dot just dismissed.
  ackAllSessionsRead(options)

  // Each write clears its dot at once and puts it back when the backend refuses.
  const results = await Promise.allSettled(flagged.map(row => markSessionUnread(row, false)))
  const failed = results.find(result => result.status === 'rejected')

  if (failed) {
    notifyError(failed.reason, translateNow('sidebar.row.unreadFailed'))
  }
}
