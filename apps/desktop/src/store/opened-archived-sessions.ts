import { atom } from 'nanostores'

import type { SessionInfo } from '@/types/hermes'

import {
  $cronSessions,
  $messagingSessions,
  $sessions,
  sessionMatchesStoredId,
  setUnlistedSessionOwnerRows
} from './session'
import { $archivedSessions } from './sidebar-archive'

/**
 * Archived chats opened straight from a picker (⌘K). Archived rows never reach
 * the sessions lists, so this is how the opened chat's own surface knows it is
 * reading an archived chat (and can offer Unarchive). The sidebar's Archived
 * view needs no entry here: its rows already live in `$archivedSessions`.
 */
export const $openedArchivedSessions = atom<readonly SessionInfo[]>([])

const lineageOf = (row: Pick<SessionInfo, '_lineage_root_id' | 'id'>) => row._lineage_root_id ?? row.id

export function noteOpenedArchivedSession(row: SessionInfo): void {
  const archived = { ...row, archived: true }
  const rest = $openedArchivedSessions.get().filter(existing => !sessionMatchesStoredId(existing, row.id))

  $openedArchivedSessions.set([...rest, archived])
  // The owner ladder reads the listed rows, and an archived row is in none of
  // them, so every session-scoped RPC of the opened chat (control read, send)
  // would fail closed on a multi-profile / registry install. Park the row on
  // the off-list owner atom, like a hidden Bot Chat: owner lookups find it, the
  // sidebar never renders it, and a real listed row (after Unarchive) shadows it.
  setUnlistedSessionOwnerRows(prev => [archived, ...prev.filter(existing => lineageOf(existing) !== lineageOf(row))])
}

export function forgetOpenedArchivedSession(storedSessionId: string): void {
  const rest = $openedArchivedSessions.get().filter(row => !sessionMatchesStoredId(row, storedSessionId))

  if (rest.length !== $openedArchivedSessions.get().length) {
    $openedArchivedSessions.set(rest)
  }
}

/**
 * The archived row for the chat a surface shows, or null when it is not
 * archived. A row listed live (not archived) in the session lists wins: every
 * unarchive door (sidebar menu, Settings › Sessions, this bar) puts the row
 * back there, so a chat restored elsewhere drops its archived state here too.
 */
export function archivedRowForStoredSession(storedSessionId: null | string | undefined): null | SessionInfo {
  if (!storedSessionId) {
    return null
  }

  const matches = (row: SessionInfo) => sessionMatchesStoredId(row, storedSessionId)

  const listedLive = [$sessions.get(), $cronSessions.get(), $messagingSessions.get()].some(list =>
    list.some(row => !row.archived && matches(row))
  )

  if (listedLive) {
    return null
  }

  return $openedArchivedSessions.get().find(matches) ?? $archivedSessions.get().find(matches) ?? null
}

export const ARCHIVED_ROW_STORES = [
  $openedArchivedSessions,
  $archivedSessions,
  $sessions,
  $cronSessions,
  $messagingSessions
] as const
