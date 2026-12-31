import { changeNoticeConnectionMatches, normalizeChangeProfile } from '@/store/change-notice-keys'
import { dropCoveredRows, putCoveredRow } from '@/store/covered-session-rows'
import { $cronSessions, $messagingSessions, $sessions, sessionMatchesStoredId } from '@/store/session'
import { primaryConnectionId } from '@/store/session-copy'
import { removalOwner, type SessionRemovalOwnerSource } from '@/store/session-removal'
import { dropSidebarSnapshotRows, isSidebarSnapshotRow, returnSidebarSnapshotRow } from '@/store/sidebar-snapshot'
import type { SessionInfo } from '@/types/hermes'

// The chat list is remembered twice: per gateway for one that goes away, and per machine and agent for the
// next launch. Both outlive the optimistic hide of an archived or deleted chat (#173553), so they follow
// the three lists here: every writer passes through these stores.

const machineOf = (row: SessionInfo) => row.connection_id?.trim() || primaryConnectionId() || null

const chatIdsOf = (row: SessionInfo) =>
  [row.id, row._lineage_root_id, ...(row._lineage_ids ?? [])].filter((id): id is string => Boolean(id))

/** Rows of this owner's chat; another machine or agent can hold the same id. */
const isChatOf = (connectionId: null | string, profile: null | string | undefined, ids: readonly string[]) => (row: SessionInfo) =>
  ids.some(id => sessionMatchesStoredId(row, id)) &&
  normalizeChangeProfile(row.profile) === normalizeChangeProfile(profile) &&
  changeNoticeConnectionMatches(row.connection_id ?? null, connectionId)

/** The backend archived or deleted this chat. Called once that is certain, not by the list losing the row:
 *  a gateway switch empties the lists, and an optimistic hide can still fail. */
export function forgetRemovedChat(source: SessionRemovalOwnerSource, chatIds: Array<null | string | undefined>): void {
  const owner = removalOwner(source)
  const ids = chatIds.filter((id): id is string => Boolean(id))

  if (!owner || !ids.length) {
    return
  }

  const removed = isChatOf(owner.connectionId, owner.profile, ids)

  dropCoveredRows(removed)
  dropSidebarSnapshotRows(ids, removed)
}

/** Remember every row that is new or changed in `slice`; a chat that moved here leaves the other copies. */
function rememberListedRows(slice: string, rows: readonly SessionInfo[], previous: readonly SessionInfo[] = []): void {
  const known = new Set(previous)

  for (const [index, row] of rows.entries()) {
    // A saved row is not news, and an unsent or archived chat is not one the gateway lists.
    if (known.has(row) || isSidebarSnapshotRow(row) || row.archived || !(row.message_count || row._voice_chat)) {
      continue
    }

    const machine = machineOf(row)
    const before = previous[index]

    // A renamed agent: its chats are remembered under the old name until the next answer, not under both.
    if (before?.id === row.id && machineOf(before) === machine && before.profile !== row.profile) {
      continue
    }

    const ids = chatIdsOf(row)
    const same = isChatOf(machine, row.profile, ids)

    if (machine) {
      putCoveredRow(slice, machine, row, same)
    }

    const leftRecents = dropCoveredRows(same, slice).includes('recents')

    if (leftRecents) {
      dropSidebarSnapshotRows(ids, same)
    } else if (slice === 'recents') {
      returnSidebarSnapshotRow(row, same)
    }
  }
}

$sessions.listen((rows, previous) => rememberListedRows('recents', rows, previous))
$cronSessions.listen((rows, previous) => rememberListedRows('cron', rows, previous))
$messagingSessions.listen((rows, previous) => rememberListedRows('messaging', rows, previous))
