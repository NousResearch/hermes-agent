import {
  _resetRemovedChatsForTests,
  chatKeysOf,
  type ChatList,
  isRemovedChat
} from '@/store/removed-chat-copies'
import { $cronSessions, $messagingSessions, $sessions } from '@/store/session'
import { isSidebarSnapshotRow } from '@/store/sidebar-snapshot'
import type { SessionInfo } from '@/types/hermes'

interface CoveredPage {
  /** What was listed when the answer landed. */
  onScreen: readonly SessionInfo[]
  rows: SessionInfo[]
}

// Per sidebar slice, per saved gateway: the rows of the last answer that covered it. In memory only.
const latest = new Map<ChatList, Map<string, CoveredPage>>()

const ownerOf = (row: SessionInfo) => row.connection_id?.trim() || ''

const namesChatIn = (rows: readonly SessionInfo[]) => {
  const keys = new Set(rows.flatMap(chatKeysOf))

  return (row: SessionInfo) => chatKeysOf(row).some(key => keys.has(key))
}

/** One silent gateway's chats: those that joined the list since its last answer (a change notice, Undo or a
 *  restore put them there), then the rows of that answer, less a chat another list shows now. */
function carriedRows(slice: ChatList, connectionId: string, page: CoveredPage, onScreen: readonly SessionInfo[]) {
  const listed = (rows: readonly SessionInfo[]) =>
    rows.filter(row => ownerOf(row) === connectionId && !isSidebarSnapshotRow(row))
  const answered = namesChatIn(page.rows)
  // Kept on screen for being pinned or open although the answer no longer named it: not news.
  const keptAnyway = namesChatIn(listed(page.onScreen).filter(row => !answered(row)))
  const joined = listed(onScreen).filter(
    row => !row.archived && Boolean(row.message_count || row._voice_chat) && !keptAnyway(row)
  )
  const lists = { cron: $cronSessions, messaging: $messagingSessions, recents: $sessions }
  const elsewhere = Object.entries(lists).flatMap(([name, list]) => (name === slice ? [] : listed(list.get())))
  const shown = namesChatIn([...joined, ...elsewhere])

  return [...joined, ...page.rows.filter(row => !shown(row))]
}

/**
 * The rows to carry for the gateways an answer did not cover (`uncovered`): the rows of the last
 * answer that covered each one, an empty one included, with what its list gained since, else that
 * gateway's rows on screen; never a chat removed since. Every other gateway this slice has seen is
 * covered by this answer, so its rows here are remembered (none counts). An answer that names no
 * coverage changes nothing and carries the rows on screen.
 */
export function latestCoveredRows(
  slice: ChatList,
  onScreen: SessionInfo[],
  incoming: SessionInfo[],
  uncovered: readonly string[] | undefined
): SessionInfo[] {
  if (uncovered === undefined) {
    return onScreen
  }

  const known = latest.get(slice) ?? new Map<string, CoveredPage>()
  const unread = new Set(uncovered)
  latest.set(slice, known)

  for (const id of new Set([...known.keys(), ...onScreen.map(ownerOf), ...incoming.map(ownerOf)])) {
    if (id && !unread.has(id)) {
      known.set(id, { onScreen, rows: incoming.filter(row => ownerOf(row) === id) })
    }
  }

  return uncovered
    .flatMap(id => {
      const page = known.get(id)

      return page ? carriedRows(slice, id, page, onScreen) : onScreen.filter(row => ownerOf(row) === id)
    })
    .filter(row => !isRemovedChat(row, slice))
}

export function _resetCoveredSessionRowsForTests(): void {
  latest.clear()
  _resetRemovedChatsForTests()
}
