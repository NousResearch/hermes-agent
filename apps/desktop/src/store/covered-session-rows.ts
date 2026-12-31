import type { SessionInfo } from '@/types/hermes'

// Per sidebar slice, per saved gateway: the rows of the last answer that covered it. In memory only.
const latest = new Map<string, Map<string, SessionInfo[]>>()

const ownerOf = (row: SessionInfo) => row.connection_id?.trim() || ''

/**
 * The rows to carry for the gateways an answer did not cover (`uncovered`): the rows of the last
 * answer that covered each one, an empty one included, else that gateway's rows on screen. Every
 * other gateway this slice has seen is covered by this answer, so its rows here are remembered
 * (none counts). An answer that names no coverage changes nothing and carries the rows on screen.
 */
export function latestCoveredRows(
  slice: string,
  onScreen: SessionInfo[],
  incoming: SessionInfo[],
  uncovered: readonly string[] | undefined
): SessionInfo[] {
  if (uncovered === undefined) {
    return onScreen
  }

  const known = latest.get(slice) ?? new Map<string, SessionInfo[]>()
  const unread = new Set(uncovered)
  latest.set(slice, known)

  for (const id of new Set([...known.keys(), ...onScreen.map(ownerOf), ...incoming.map(ownerOf)])) {
    if (id && !unread.has(id)) {
      known.set(id, incoming.filter(row => ownerOf(row) === id))
    }
  }

  return uncovered.flatMap(id => known.get(id) ?? onScreen.filter(row => ownerOf(row) === id))
}

export const remembersCoveredRows = (): boolean => latest.size > 0

/** Forget chats that were archived or deleted since the last answer: their gateway can leave before the
 *  next one. `keep` spares one slice, for chats that moved there. Returns what Recents forgot. */
export function dropCoveredRows(removed: (row: SessionInfo) => boolean, keep?: string): SessionInfo[] {
  const leftRecents: SessionInfo[] = []

  for (const [slice, pages] of latest) {
    for (const [id, rows] of slice === keep ? [] : pages) {
      const dropped = new Set(rows.filter(removed))

      if (dropped.size) {
        pages.set(id, rows.filter(row => !dropped.has(row)))
        leftRecents.push(...(slice === 'recents' ? dropped : []))
      }
    }
  }

  return leftRecents
}

/** Remember one gateway's listed rows, each chat once: `sameAs` finds the older copies they replace. A
 *  gateway no answer has covered yet stays unknown, so its rows on screen are still the ones carried. */
export function putCoveredRows(
  slice: string,
  connectionId: string,
  listed: readonly SessionInfo[],
  sameAs: (rows: readonly SessionInfo[]) => (row: SessionInfo) => boolean
): void {
  const pages = latest.get(slice)
  const rows = pages?.get(connectionId)

  if (!pages || !rows) {
    return
  }

  const remembered = new Set(rows)
  const fresh = listed.filter(row => !remembered.has(row))

  if (fresh.length) {
    const older = sameAs(fresh)
    pages.set(connectionId, [...fresh.reverse(), ...rows.filter(row => !older(row))])
  }
}

export function _resetCoveredSessionRowsForTests(): void {
  latest.clear()
}
