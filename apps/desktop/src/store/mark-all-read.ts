/**
 * The redesign's "Mark all as read": exactly the chats its sidebar lists right now. The mounted lists
 * and agent cards report what they show, so a chat behind a filter, a fold, a search or a hidden agent
 * keeps its dot, on every machine. An unread dot has two sources (session-dot-state.ts): this app's
 * finish markers, and the flag the backend stores for a chat, which "Mark as unread" sets. The button
 * shows while a listed chat has either, and the action clears both (#175955).
 */
import { computed, map } from 'nanostores'
import { useEffect, useId } from 'react'

import { translateNow } from '@/i18n/runtime'
import { sameList } from '@/lib/same-props'
import type { SessionInfo } from '@/types/hermes'

import { agentSidebarKey } from './agent-sidebar-preferences'
import { notifyError } from './notifications'
import { $sessionDotStateById } from './session-dot-state'
import { $unreadFinishedMarkers, ackListedSessionsRead, splitUnreadMarkers } from './session-unread'
import { $unreadWriteGuard, guardedUnread, markSessionUnread } from './session-unread-remote'

const $listedRows = map<Record<string, readonly SessionInfo[]>>({})
/** The agents whose card, and so whose own Bot Chat, is listed: `agentSidebarKey` by card. */
const $listedAgents = map<Record<string, string>>({})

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

/** Report an agent card on screen; null while a search or filter narrows the list to chats. */
export function useListedAgent(key: null | string): void {
  const id = useId()

  useEffect(() => {
    if (key) {
      $listedAgents.setKey(id, key)

      return () => $listedAgents.setKey(id, undefined)
    }
  }, [id, key])
}

const rowKey = (row: SessionInfo) => JSON.stringify([row.connection_id ?? '', row.profile || 'default', row.id])

/** Each listed chat once. */
const $listedChats = computed($listedRows, lists => [
  ...new Map(
    Object.values(lists)
      .flat()
      .filter(row => !row.provisional)
      .map(row => [rowKey(row), row])
  ).values()
])

/** Whether a listed chat shows an unread dot that `markListedChatsRead` would clear. */
export const $hasListedUnread = computed(
  [$listedChats, $listedAgents, $sessionDotStateById, $unreadWriteGuard, $unreadFinishedMarkers],
  (rows, agents, dots, guard, markers) => {
    const listed = new Set(Object.values(agents))

    return (
      // As the row paints it: a chat that is running or waiting shows that instead of its unread dot.
      rows.some(row => (dots[row.id] ?? (guardedUnread(row, guard.get(row.id)) ? 'unread' : 'idle')) === 'unread') ||
      Object.entries(markers).some(([profile, ids]) =>
        splitUnreadMarkers(profile, ids).connections.some(connectionId =>
          listed.has(agentSidebarKey({ connectionId, profile }))
        )
      )
    )
  }
)

/** Resolves to the chats whose stored flag was cleared, for a list that holds its own copies. */
export async function markListedChatsRead(): Promise<SessionInfo[]> {
  const rows = $listedChats.get()
  const agents = new Set(Object.values($listedAgents.get()))
  const guard = $unreadWriteGuard.get()
  const flagged = rows.filter(row => guardedUnread(row, guard.get(row.id)))

  ackListedSessionsRead(rows, (connectionId, profile) => agents.has(agentSidebarKey({ connectionId, profile })))

  // Each write clears its dot at once and puts it back when the backend refuses.
  const results = await Promise.allSettled(flagged.map(row => markSessionUnread(row, false)))
  const failed = results.find(result => result.status === 'rejected')

  if (failed) {
    notifyError(failed.reason, translateNow('sidebar.row.unreadFailed'))
  }

  return flagged.filter((_, index) => results[index].status === 'fulfilled')
}
