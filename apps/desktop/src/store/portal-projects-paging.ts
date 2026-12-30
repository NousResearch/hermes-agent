import type { SessionInfo } from '@/hermes'
import type { PortalProjectBackendSessions } from '@/store/portal-projects'
import {
  $removedSessionIds,
  captureSessionTombstoneGenerations,
  sessionRemovalIntersected,
  type SessionTombstoneGenerationSnapshot,
  tombstoneRowIds
} from '@/store/session-removal'

export function dedupeSessionsById(rows: readonly SessionInfo[]): SessionInfo[] {
  const seen = new Set<string>()
  const out: SessionInfo[] = []

  for (const row of rows) {
    if (row?.id && !seen.has(row.id)) {
      seen.add(row.id)
      out.push(row)
    }
  }

  return out
}

interface PagedPortalHeadInput {
  freshRows: SessionInfo[]
  freshSessionCount: number
  freshSessionIds: string[]
  hasMore: boolean
  loadingMore: boolean
  nextCursor: null | string
  removalSnapshot?: SessionTombstoneGenerationSnapshot
  shelfSessions: SessionInfo[]
}

export function isCachedPortalRowRemoved(
  row: SessionInfo,
  removedNow: ReadonlySet<string>,
  snapshot: SessionTombstoneGenerationSnapshot | undefined
): boolean {
  return tombstoneRowIds(row).some(
    id => removedNow.has(id) || (snapshot !== undefined && sessionRemovalIntersected(snapshot, id))
  )
}

export function collectRowIdentityIds(rows: readonly SessionInfo[]): Set<string> {
  return new Set(rows.flatMap(row => tombstoneRowIds(row)).filter(Boolean))
}

function rowSharesIdentity(row: SessionInfo, ids: ReadonlySet<string>): boolean {
  return tombstoneRowIds(row).some(id => Boolean(id) && ids.has(id))
}

/** Where "Load more" goes on below a kept older tail: at the tail's own cursor. An unpaged list has none, so where it
 *  ends short of the total, only the fresh page can load the rest. */
function pagingAfterOlderTail(
  prev: PortalProjectBackendSessions | undefined,
  shownCount: number,
  input: PagedPortalHeadInput
): Pick<PagedPortalHeadInput, 'hasMore' | 'nextCursor'> {
  const endsShort = prev?.paged === false && shownCount < input.freshSessionCount

  return endsShort ? input : { hasMore: Boolean(prev?.hasMore), nextCursor: prev?.nextCursor ?? null }
}

/** Counts rows that share no identity with an earlier row, so repeated copies and lineage aliases
 *  of one conversation count once. */
function countDistinctConversations(rows: readonly SessionInfo[]): number {
  const seenIds = new Set<string>()
  let count = 0

  for (const row of rows) {
    if (!rowSharesIdentity(row, seenIds)) {
      count += 1
    }

    for (const id of tombstoneRowIds(row)) {
      if (id) {
        seenIds.add(id)
      }
    }
  }

  return count
}

interface PagedTailContext {
  hadLoadedTail: boolean
  locallyRemovedCount: number
  removedNow: ReadonlySet<string>
  survivingPrev: readonly SessionInfo[]
}

/** True when a head refresh makes the cached older tail stale: the backend total shrank by more
 *  than local removals explain, or, for an exhausted paged list with a loaded tail, the total grew past
 *  the cached baseline and the cached conversations plus the reply's page 1 and shelf still fall
 *  short of the new total. */
function isStalePagedTail(
  prev: PortalProjectBackendSessions | undefined,
  input: PagedPortalHeadInput,
  ctx: PagedTailContext
): boolean {
  if (prev === undefined) {
    return false
  }

  const unexpectedShrink = input.freshSessionCount < Math.max(0, prev.sessionCount - ctx.locallyRemovedCount)
  // A live delta can insert a chat without updating `sessionCount`, so the distinct surviving cached
  // conversation count floors the baseline. Once the total grows past it, reopen paging if the cached
  // conversations plus every conversation in this reply still cannot account for the new total.
  const survivingKnownRows = [
    ...ctx.survivingPrev,
    ...(prev.shelfSessions ?? []).filter(
      row => !isCachedPortalRowRemoved(row, ctx.removedNow, prev.tailRemovalSnapshot)
    )
  ]
  const growthBaseline = Math.max(prev.sessionCount, countDistinctConversations(survivingKnownRows))
  const unexplainedGrowth =
    prev.paged !== false &&
    prev.hasMore === false &&
    ctx.hadLoadedTail &&
    input.freshSessionCount > growthBaseline &&
    countDistinctConversations([...survivingKnownRows, ...input.freshRows, ...input.shelfSessions]) <
      input.freshSessionCount

  return unexpectedShrink || unexplainedGrowth
}

/** Single pure reducer for first-page paged merges (used by both `projects.tree` and forced
 *  `projects.project_sessions` head refreshes). Drops locally removed rows across tombstone clears,
 *  drops stale tails (`isStalePagedTail`), and resets to page 1 + fresh cursor when a >=page-size
 *  burst leaves no overlap with previously loaded rows (preventing permanent gaps). */
export function mergePagedPortalProjectHead(
  prev: PortalProjectBackendSessions | undefined,
  input: PagedPortalHeadInput
): PortalProjectBackendSessions {
  const removedNow = $removedSessionIds.get()
  const freshRows = input.freshRows.filter(row => !isCachedPortalRowRemoved(row, removedNow, input.removalSnapshot))
  const shelfSessions = input.shelfSessions.filter(
    row => !isCachedPortalRowRemoved(row, removedNow, input.removalSnapshot)
  )
  const freshIds = collectRowIdentityIds(freshRows)
  const prevRows = prev?.sessions ?? []
  const prevSnapshot = prev?.tailRemovalSnapshot
  const hadLoadedTail = prevRows.length > freshRows.length
  const survivingPrev = hadLoadedTail
    ? prevRows.filter(row => !isCachedPortalRowRemoved(row, removedNow, prevSnapshot))
    : []
  const locallyRemovedCount = hadLoadedTail ? prevRows.length - survivingPrev.length : 0
  const prevIds = new Set(survivingPrev.map(row => row.id))
  const overlapsPrev = freshRows.some(row => prevIds.has(row.id))
  const contiguous = !input.hasMore || overlapsPrev
  const staleTail = isStalePagedTail(prev, input, { hadLoadedTail, locallyRemovedCount, removedNow, survivingPrev })
  const freshShelfByIdentity = new Map<string, SessionInfo>()

  for (const row of shelfSessions) {
    for (const id of tombstoneRowIds(row)) {
      if (id) {
        freshShelfByIdentity.set(id, row)
      }
    }
  }

  const olderTail =
    hadLoadedTail && contiguous && !staleTail
      ? survivingPrev
          .filter(row => !rowSharesIdentity(row, freshIds))
          .map(row => {
            for (const id of tombstoneRowIds(row)) {
              const refreshed = freshShelfByIdentity.get(id)

              if (refreshed) {
                return refreshed
              }
            }

            return row
          })
      : []
  const keptOlderTail = olderTail.length > 0
  const mergedSessions = keptOlderTail ? dedupeSessionsById([...freshRows, ...olderTail]) : freshRows
  const { hasMore, nextCursor } = keptOlderTail ? pagingAfterOlderTail(prev, mergedSessions.length, input) : input
  const combinedIds = Array.from(
    new Set([...input.freshSessionIds, ...mergedSessions.map(row => row.id), ...shelfSessions.map(row => row.id)])
  )
  const tailRemovalSnapshot = keptOlderTail
    ? (prevSnapshot ?? input.removalSnapshot ?? captureSessionTombstoneGenerations())
    : (input.removalSnapshot ?? captureSessionTombstoneGenerations())

  return {
    failed: false,
    hasMore,
    loading: false,
    loadingMore: input.loadingMore,
    nextCursor,
    paged: true,
    sessionCount: Math.max(mergedSessions.length, input.freshSessionCount),
    sessionIds: combinedIds,
    sessions: mergedSessions,
    shelfSessions,
    tailRemovalSnapshot
  }
}
