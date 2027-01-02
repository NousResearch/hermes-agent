import { normalizeChangeProfile } from '@/store/change-notice-keys'
import { nextDeltaFenceTick } from '@/store/delta-refresh-watermarks'
import { primaryConnectionId } from '@/store/session-copy'
import {
  $removedSessionIds,
  removalOwner,
  type SessionRemovalOwnerSource,
  tombstoneRowIds
} from '@/store/session-removal'
import { dropSidebarSnapshotRows } from '@/store/sidebar-snapshot'
import type { SessionInfo } from '@/types/hermes'

export type ChatList = 'cron' | 'messaging' | 'recents'

const ALL_LISTS: readonly ChatList[] = ['cron', 'messaging', 'recents']

interface Removal {
  /** Fence tick at which the removal was known: a list read before it can still hold the chat. */
  at: number
  keys: Set<string>
  lists: Set<ChatList>
}

// Chats a gateway confirmed as archived or deleted, one entry per chat, under every id it has had. The rows
// remembered for a gateway that goes away outlive the optimistic hide (#173553); they are never edited, only
// read through this log. It lives as long as they do: in memory, for the life of the window.
const removals = new Map<string, Removal>()
// Every bare id the log has named: rows it never did cost one lookup.
const loggedIds = new Set<string>()

const chatKey = (connectionId: null | string | undefined, profile: null | string | undefined, id: string) =>
  JSON.stringify([connectionId?.trim() || primaryConnectionId() || '', normalizeChangeProfile(profile), id])

/** A chat's machine, agent and ids: another machine or agent can hold a chat with the same id. */
export const chatKeysOf = (row: SessionInfo): string[] =>
  tombstoneRowIds(row).map(id => chatKey(row.connection_id, row.profile, id))

const removalsOf = (row: SessionInfo): Removal[] =>
  tombstoneRowIds(row).flatMap(id =>
    loggedIds.has(id) ? (removals.get(chatKey(row.connection_id, row.profile, id)) ?? []) : []
  )

/** The backend archived or deleted this chat. `lists` are those the answer is recent enough to change. */
export function forgetRemovedChat(
  source: SessionRemovalOwnerSource,
  chatIds: Array<null | string | undefined>,
  { at = nextDeltaFenceTick(), lists = ALL_LISTS }: { at?: number; lists?: readonly ChatList[] } = {}
): void {
  const owner = removalOwner(source)
  const ids = chatIds.filter((id): id is string => Boolean(id))

  if (!owner || !ids.length || !lists.length) {
    return
  }

  const entry: Removal = {
    at,
    keys: new Set(ids.map(id => chatKey(owner.connectionId, owner.profile, id))),
    lists: new Set(lists)
  }

  for (const known of new Set([...entry.keys].map(key => removals.get(key)))) {
    entry.at = Math.max(entry.at, known?.at ?? 0)
    known?.keys.forEach(key => entry.keys.add(key))
    known?.lists.forEach(list => entry.lists.add(list))
  }

  entry.keys.forEach(key => removals.set(key, entry))
  ids.forEach(id => loggedIds.add(id))

  if (lists.includes('recents')) {
    dropSidebarSnapshotRows(ids, row => chatKeysOf(row).some(key => entry.keys.has(key)))
  }
}

export const isRemovedChat = (row: SessionInfo, list: ChatList): boolean =>
  removals.size > 0 && removalsOf(row).some(({ lists }) => lists.has(list))

/** The chat is listed again: by Undo or a restore, or by an answer read (`readAt`) after its removal. */
export function chatListedAgain(row: SessionInfo, readAt = Number.POSITIVE_INFINITY): void {
  for (const { at, keys } of removalsOf(row)) {
    if (readAt > at) {
      keys.forEach(key => removals.delete(key))
    }
  }
}

/** A list answer without the chats removed since it was asked for; those it lists after that are back. */
export function dropRemovedSince(rows: SessionInfo[], list: ChatList, readAt: number): SessionInfo[] {
  if (!removals.size) {
    return rows
  }

  const hidden = $removedSessionIds.get()

  return rows.filter(row => {
    if (!tombstoneRowIds(row).some(id => hidden.has(id))) {
      chatListedAgain(row, readAt)
    }

    return !isRemovedChat(row, list)
  })
}

export function _resetRemovedChatsForTests(): void {
  removals.clear()
  loggedIds.clear()
}
