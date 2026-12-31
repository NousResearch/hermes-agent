import { changeNoticeConnectionMatches, normalizeChangeProfile } from '@/store/change-notice-keys'
import { dropCoveredRows } from '@/store/covered-session-rows'
import { sessionMatchesStoredId } from '@/store/session'
import { removalOwner, type SessionRemovalOwnerSource } from '@/store/session-removal'
import { dropSidebarSnapshotRows } from '@/store/sidebar-snapshot'
import type { SessionInfo } from '@/types/hermes'

/** The backend archived or deleted this chat: forget it in the copies of the list kept for a gateway
 *  that goes away and for the next launch. They outlive the optimistic hide, so the chat came back from
 *  them (#173553). Only this owner's chat goes; another machine or agent can hold the same id. */
export function forgetRemovedChat(source: SessionRemovalOwnerSource, chatIds: Array<null | string | undefined>): void {
  const owner = removalOwner(source)
  const ids = chatIds.filter((id): id is string => Boolean(id))

  if (!owner || !ids.length) {
    return
  }

  const removed = (row: SessionInfo) =>
    normalizeChangeProfile(row.profile) === normalizeChangeProfile(owner.profile) &&
    changeNoticeConnectionMatches(row.connection_id ?? null, owner.connectionId) &&
    ids.some(id => sessionMatchesStoredId(row, id))

  dropCoveredRows(removed)
  dropSidebarSnapshotRows(ids, removed)
}
