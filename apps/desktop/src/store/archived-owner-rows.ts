/**
 * An archived chat is in no listed slice, but its open tab still needs its title and its archived
 * state. Its row parks on `$unlistedSessionOwnerRows` (owner lookups read it, the sidebar never
 * lists it) for as long as it stays archived.
 */

import type { SessionInfo } from '@/types/hermes'

import { $selectedStoredSessionId, sessionMatchesStoredId, setUnlistedSessionOwnerRows } from './session'
import { sessionRowMatchesOwner } from './session-row-owner'
import { hasSessionTile } from './session-states'

type RowOwner = Pick<SessionInfo, 'connection_id' | 'profile'> | undefined

const parkedCopyOf = (storedSessionId: string, owner: RowOwner) => (row: SessionInfo) =>
  row.archived === true &&
  sessionMatchesStoredId(row, storedSessionId) &&
  sessionRowMatchesOwner(row, { connectionId: owner?.connection_id, profile: owner?.profile })

/** The chat was restored: its parked archived copy must not outlive the archive. */
export function retireArchivedOwnerRow(storedSessionId: string, owner: RowOwner): void {
  const parked = parkedCopyOf(storedSessionId, owner)

  setUnlistedSessionOwnerRows(prev => (prev.some(parked) ? prev.filter(row => !parked(row)) : prev))
}

/** A backend change notice re-read `row`: keep an open tab's copy of it in step with its archive
 *  state, whichever device archived or restored it. */
export function syncArchivedOwnerRow(row: SessionInfo): void {
  const open = $selectedStoredSessionId.get() === row.id || hasSessionTile(row.id)

  retireArchivedOwnerRow(row.id, row)

  if (row.archived && open) {
    setUnlistedSessionOwnerRows(prev => [row, ...prev])
  }
}
