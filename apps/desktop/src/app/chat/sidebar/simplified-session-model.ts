import type { SessionInfo } from '@/hermes'
import { isUnpinnedInProfile, pinBelongsToProfile } from '@/store/layout'
import { sessionPinId } from '@/store/session'

import { sessionRowKey } from './simplified-session-identity'

export function ambiguousSessionIds(rows: readonly SessionInfo[]): Set<string> {
  const seen = new Map<string, string>()
  const ambiguous = new Set<string>()

  for (const row of rows) {
    const ownerKey = sessionRowKey(row)

    if (seen.has(row.id) && seen.get(row.id) !== ownerKey) {
      ambiguous.add(row.id)
    }

    seen.set(row.id, ownerKey)
  }

  return ambiguous
}

/**
 * Backend pins are authoritative; a legacy bare-id hint cannot choose between owners.
 *
 * PER-PROFILE SCOPING: a pin belongs to the profile that owns the
 * conversation (`sessions.pinned` lives in that profile's state.db), so a
 * local pin id only marks a row of the SAME profile. Without that check a
 * pin made in profile A marks profile B's row (session ids are only unique
 * inside a profile) and B's sidebar shows a chat the user never pinned
 * there.
 */
export function simplifiedPins(
  rows: readonly SessionInfo[],
  pinIds: readonly string[],
  pending: ReadonlySet<string>,
  pinOverride?: (row: SessionInfo) => boolean | undefined,
  belongsToProfile: (pinId: string, profile: string | null | undefined) => boolean = pinBelongsToProfile,
  isUnpinned: (pinId: string, profile: string | null | undefined) => boolean = isUnpinnedInProfile
) {
  const ambiguous = ambiguousSessionIds(rows)
  // Rank/containment in one pass: a pin drag re-sorts every row, so an indexOf per row is O(S × P).
  const rankById = new Map<string, number>()

  for (const [index, id] of pinIds.entries()) {
    if (!rankById.has(id)) {
      rankById.set(id, index)
    }
  }

  return rows
    .filter(row => {
      const override = pinOverride?.(row)

      if (override !== undefined) {
        return override
      }

      const local = rankById.has(sessionPinId(row)) && !ambiguous.has(row.id)

      if (pending.has(row.id) || pending.has(sessionPinId(row))) {
        return local
      }

      return row.pinned === true || (row.pinned === undefined && local)
    })
    .filter(row => {
      // The server flag on a row is that row's OWN profile's flag, so it needs
      // no owner check — but a LOCAL pin id does: it may name a pin of another
      // profile that happens to share the id.
      if (row.pinned === true) {
        return true
      }

      return belongsToProfile(sessionPinId(row), row.profile)
    })
    .filter(row => {
      // The user unpinned this conversation here and the durable write has not
      // landed yet: the row still says pinned. Listing it now is the "the
      // chat comes back pinned" bug.
      if (row.pinned !== true) {
        return true
      }

      return !isUnpinned(sessionPinId(row), row.profile)
    })
    // `pinIds.length` is the sentinel that keeps every unpinned row after every pinned one.
    .sort(
      (a, b) =>
        (rankById.get(sessionPinId(a)) ?? pinIds.length) - (rankById.get(sessionPinId(b)) ?? pinIds.length)
    )
}
