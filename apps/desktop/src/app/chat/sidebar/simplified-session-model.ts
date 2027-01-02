import { ambientOwnerConnectionId } from '@/api/client'
import type { SessionInfo } from '@/hermes'
import { sessionPinId } from '@/store/session'

import { sessionOwnerKey } from './simplified-session-identity'

export function ambiguousSessionIds(
  rows: readonly SessionInfo[],
  ambient = ambientOwnerConnectionId(),
  installIdOf?: (connectionId: string) => string | undefined
): Set<string> {
  const seen = new Map<string, string>()
  const ambiguous = new Set<string>()

  for (const row of rows) {
    const ownerKey = sessionOwnerKey(row, row.id, ambient, installIdOf)

    if (seen.has(row.id) && seen.get(row.id) !== ownerKey) {
      ambiguous.add(row.id)
    }

    seen.set(row.id, ownerKey)
  }

  return ambiguous
}

/**
 * Search hits that may join the `shown` listed rows. Transferring an agent copies its chats to
 * another machine under the same ids, and one id with two owners loses its Pin, Archive and Delete.
 * So a copy known (by install id) to be on another machine is left out, as in the list itself. The
 * one kept is the shown one, else the one `listed`, else the first. Unknown machines keep both rows.
 */
export function searchHitsWithoutCopies(
  hits: readonly SessionInfo[],
  shown: readonly SessionInfo[],
  listed: readonly SessionInfo[],
  ambient: string | undefined,
  installIdOf: (connectionId: string) => string | undefined
): SessionInfo[] {
  const installOf = (row: SessionInfo) => installIdOf(row.connection_id?.trim() || ambient || 'local')
  const copyKey = (row: SessionInfo) => JSON.stringify([installOf(row), row.id])
  const listedCopies = new Set(listed.map(copyKey))
  const installs = new Map<string, Set<string>>()

  for (const row of shown) {
    const install = installOf(row)

    if (install) {
      installs.set(row.id, (installs.get(row.id) ?? new Set()).add(install))
    }
  }

  for (const hit of [...hits.filter(row => listedCopies.has(copyKey(row))), ...hits]) {
    const install = installOf(hit)

    if (install && !installs.has(hit.id)) {
      installs.set(hit.id, new Set([install]))
    }
  }

  return hits.filter(hit => {
    const install = installOf(hit)

    return !install || installs.get(hit.id)!.has(install)
  })
}

/** Backend pins are authoritative; a legacy bare-id hint cannot choose between owners. */
export function simplifiedPins(
  rows: readonly SessionInfo[],
  pinIds: readonly string[],
  pending: ReadonlySet<string>,
  pinOverride?: (row: SessionInfo) => boolean | undefined,
  ambient = ambientOwnerConnectionId(),
  installIdOf?: (connectionId: string) => string | undefined,
  pendingApplies?: (row: SessionInfo) => boolean
) {
  const ambiguous = ambiguousSessionIds(rows, ambient, installIdOf)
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

      const pinId = sessionPinId(row)
      const local = rankById.has(pinId) && !ambiguous.has(row.id)
      const isPending = pendingApplies
        ? pendingApplies(row)
        : pending.has(row.id) || pending.has(pinId)

      if (isPending) {
        // When the caller scoped `pendingApplies` to this row's own gateway/profile,
        // the local pin set is authoritative even when another machine holds a same-ID twin.
        return pendingApplies ? rankById.has(pinId) : local
      }

      return row.pinned === true || (row.pinned === undefined && local)
    })
    .sort(
      (a, b) =>
        (rankById.get(sessionPinId(a)) ?? pinIds.length) - (rankById.get(sessionPinId(b)) ?? pinIds.length)
    )
}

/**
 * One row per chat for Pinned, a flat list across machines. One gateway can be saved twice (a direct
 * address and an SSH connection), and each connection lists its chats, so every pinned chat showed
 * twice (HADESK-486). Rows whose connections report the same install id are one chat. The copy kept
 * is the one that can open it: a copy `openable` accepts (an open tile pins the chat to its route),
 * then one on a usable connection (reachable and signed in), then the row on `owner` (the window's
 * own connection), else the first. A connection with no known install id stands for itself. A bare
 * row belongs to `owner`, as everywhere in the sidebar.
 */
export function onePinnedRowPerChat(
  rows: readonly SessionInfo[],
  gateway: {
    installIdOf: (connectionId: string) => string | undefined
    openable: (row: SessionInfo) => boolean
    unusable: ReadonlySet<string>
  },
  owner: string | null
): SessionInfo[] {
  const kept = new Map<string, { rank: number; row: SessionInfo }>()

  for (const row of rows) {
    const connection = row.connection_id || owner || ''
    const id = gateway.installIdOf(connection) ?? `connection:${connection}`
    const key = JSON.stringify([id, row.profile?.trim() || 'default', sessionPinId(row)])

    const rank =
      (gateway.openable(row) ? 0 : 4) + (gateway.unusable.has(connection) ? 2 : 0) + (connection === owner ? 0 : 1)

    const held = kept.get(key)

    if (!held || rank < held.rank) {
      kept.set(key, { rank, row })
    }
  }

  return [...kept.values()].map(entry => entry.row)
}
