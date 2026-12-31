import {
  changeNoticeConnectionMatches,
  normalizeChangeConnectionId,
  normalizeChangeProfile
} from '@/store/change-notice-keys'
import { dropCoveredRows, putCoveredRows, remembersCoveredRows } from '@/store/covered-session-rows'
import { $cronSessions, $messagingSessions, $sessions, sessionMatchesStoredId } from '@/store/session'
import { primaryConnectionId } from '@/store/session-copy'
import { removalOwner, type SessionRemovalOwnerSource } from '@/store/session-removal'
import {
  dropSidebarSnapshotRows,
  isSidebarSnapshotRow,
  mayReturnToSidebarSnapshot,
  returnSidebarSnapshotRows
} from '@/store/sidebar-snapshot'
import type { SessionInfo } from '@/types/hermes'

// The chat list is remembered twice: per gateway for one that goes away, and per machine and agent for the
// next launch. Both outlive the optimistic hide of an archived or deleted chat (#173553), so they follow
// the three lists here: every writer passes through these stores.

const machineOf = (row: SessionInfo) => row.connection_id?.trim() || primaryConnectionId() || null

const chatIdsOf = (row: SessionInfo) =>
  [row.id, row._lineage_root_id, ...(row._lineage_ids ?? [])].filter((id): id is string => Boolean(id))

/** Finds rows of the same chats as `rows`, by any id a chat has had, in one lookup per id. Another machine
 *  or agent can hold the same id: its row is another chat. */
function sameChats(rows: readonly SessionInfo[]): (row: SessionInfo) => boolean {
  const ownersById = new Map<string, { machine: null | string; profile: string }[]>()

  for (const row of rows) {
    const owner = { machine: normalizeChangeConnectionId(machineOf(row)), profile: normalizeChangeProfile(row.profile) }

    for (const id of new Set(chatIdsOf(row))) {
      const owners = ownersById.get(id)

      if (!owners) {
        ownersById.set(id, [owner])
      } else if (!owners.some(({ machine, profile }) => machine === owner.machine && profile === owner.profile)) {
        owners.push(owner)
      }
    }
  }

  const held = (row: SessionInfo, id: null | string | undefined) =>
    Boolean(
      id &&
      ownersById
        .get(id)
        ?.some(
          ({ machine, profile }) =>
            profile === normalizeChangeProfile(row.profile) && machine === normalizeChangeConnectionId(row.connection_id)
        )
    )

  return row => held(row, row.id) || held(row, row._lineage_root_id) || Boolean(row._lineage_ids?.some(id => held(row, id)))
}

/** The backend archived or deleted this chat. Called once that is certain, not by the list losing the row:
 *  a gateway switch empties the lists, and an optimistic hide can still fail. */
export function forgetRemovedChat(source: SessionRemovalOwnerSource, chatIds: Array<null | string | undefined>): void {
  const owner = removalOwner(source)
  const ids = chatIds.filter((id): id is string => Boolean(id))

  if (!owner || !ids.length) {
    return
  }

  const removed = (row: SessionInfo) =>
    ids.some(id => sessionMatchesStoredId(row, id)) &&
    normalizeChangeProfile(row.profile) === normalizeChangeProfile(owner.profile) &&
    changeNoticeConnectionMatches(row.connection_id ?? null, owner.connectionId)

  dropCoveredRows(removed)
  dropSidebarSnapshotRows(ids, removed)
}

/** Rows that are new or changed in this update and name a chat the gateway lists. */
function changedRows(rows: readonly SessionInfo[], previous: readonly SessionInfo[]): SessionInfo[] {
  const moved = [...rows.keys()].filter(index => rows[index] !== previous[index])
  // One changed row is a streaming or activity patch: no set of the whole list for it.
  const known = moved.length > 1 ? new Set(previous) : null

  return moved.flatMap(index => {
    const row = rows[index]
    const before = previous[index]

    // A saved row is not news, and an unsent or archived chat is not one the gateway lists.
    if (isSidebarSnapshotRow(row) || row.archived || !(row.message_count || row._voice_chat)) {
      return []
    }

    // A renamed agent: its chats are remembered under the old name until the next answer, not under both.
    if (before?.id === row.id && before.profile !== row.profile && machineOf(before) === machineOf(row)) {
      return []
    }

    return (known ? known.has(row) : previous.includes(row)) ? [] : [row]
  })
}

/** Remember every row that is new or changed in `slice`; a chat that moved here leaves the other copies.
 *  Runs on every list update, so it walks each remembered list once, however many rows changed. */
function rememberListedRows(slice: string, rows: readonly SessionInfo[], previous: readonly SessionInfo[] = []): void {
  if (!remembersCoveredRows() && !mayReturnToSidebarSnapshot()) {
    return
  }

  const changed = changedRows(rows, previous)

  if (!changed.length) {
    return
  }

  for (const machine of new Set(changed.map(machineOf))) {
    if (machine) {
      putCoveredRows(slice, machine, changed.filter(row => machineOf(row) === machine), sameChats)
    }
  }

  const leftRecents = dropCoveredRows(sameChats(changed), slice)

  if (leftRecents.length) {
    const wasInRecents = sameChats(leftRecents)
    const left = changed.filter(row => wasInRecents({ ...row, connection_id: machineOf(row) ?? undefined }))
    dropSidebarSnapshotRows(left.flatMap(chatIdsOf), sameChats(left))
  } else if (slice === 'recents') {
    returnSidebarSnapshotRows(changed, sameChats)
  }
}

$sessions.listen((rows, previous) => rememberListedRows('recents', rows, previous))
$cronSessions.listen((rows, previous) => rememberListedRows('cron', rows, previous))
$messagingSessions.listen((rows, previous) => rememberListedRows('messaging', rows, previous))
