import { $activeGatewayProfile, normalizeProfileKey } from '@/store/profile'
import { $selectedStoredSessionId, $unlistedSessionOwnerRows, getRememberedSessionId } from '@/store/session'
import { hasSessionTile } from '@/store/session-states'
import type { SessionInfo } from '@/types/hermes'

const isUnsentRow = (row: SessionInfo) =>
  row.message_count === 0 &&
  row.tool_call_count === 0 &&
  !row.title?.trim() &&
  !row.preview?.trim() &&
  !row.archived &&
  !row.hidden

/** The main tab shows the chat, or is about to: a launch reopens the one it remembers. */
const isMainChat = (id: string) =>
  ($selectedStoredSessionId.get() ?? getRememberedSessionId(normalizeProfileKey($activeGatewayProfile.get()))) === id

/** An unsent chat that is open, in the main tab or in a tab of any agent. No gateway lists a chat
 *  before its first message, so a list without it says nothing about it: only closing it, deleting
 *  it or a listed row ends it. */
export function isOpenDraftRow(row: SessionInfo): boolean {
  return isUnsentRow(row) && (isMainChat(row.id) || hasSessionTile(row.id))
}

/** `rows` as the sidebar shows them, for the next launch: with the open unsent chats it lists beside them, and
 *  without unsent chats nothing has open any more, which no list will name again. */
export function rowsToSave(rows: readonly SessionInfo[]): readonly SessionInfo[] {
  const kept = rows.filter(row => !isUnsentRow(row) || isOpenDraftRow(row))

  const drafts = $unlistedSessionOwnerRows
    .get()
    .filter(stub => isOpenDraftRow(stub) && !kept.some(row => row.id === stub.id))

  return [...drafts, ...kept]
}
