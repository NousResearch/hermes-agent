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

/** Forget chats that were archived or deleted since the last answer: their gateway can leave before the
 *  next one. `keep` spares one slice, for a chat that moved there. Returns the slices that held one. */
export function dropCoveredRows(removed: (row: SessionInfo) => boolean, keep?: string): string[] {
  const held = new Set<string>()

  for (const [slice, pages] of latest) {
    for (const [id, rows] of slice === keep ? [] : pages) {
      const kept = rows.filter(row => !removed(row))

      if (kept.length !== rows.length) {
        pages.set(id, kept)
        held.add(slice)
      }
    }
  }

  return [...held]
}

/** Remember a listed row for `connectionId`, once: `same` finds the older copy it replaces. A gateway no
 *  answer has covered yet stays unknown, so its rows on screen are still the ones carried. */
export function putCoveredRow(
  slice: string,
  connectionId: string,
  row: SessionInfo,
  same: (row: SessionInfo) => boolean
): void {
  const pages = latest.get(slice)
  const rows = pages?.get(connectionId)

  if (rows && !rows.includes(row)) {
    pages?.set(connectionId, [row, ...rows.filter(other => !same(other))])
  }
}

export function _resetCoveredSessionRowsForTests(): void {
  latest.clear()
}
