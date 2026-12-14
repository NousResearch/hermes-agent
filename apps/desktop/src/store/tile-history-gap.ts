/**
 * A tile whose replay-gap snapshot could not be fetched.
 *
 * `session.replay_gap` means the owner's replay window no longer covers this
 * viewer, so the tile re-reads an authoritative snapshot. When that read
 * fails the transcript may be missing events (a final reply among them) while
 * everything else about the tile still looks live. The marker records that,
 * bound to the exact generation it failed under (stored id + runtime binding +
 * owner route), and only the snapshot is retried: never a resubmit. A rebind,
 * an owner change or closing the tile retires the marker, because whatever
 * replaced that generation re-read the transcript itself.
 */

import { atom } from 'nanostores'

import type { SessionOwnerRoute } from './session-request-router'
import { $sessionTiles, patchSessionTile, type SessionTile, sessionTileDelegate } from './session-states'
import { sameSessionOwner } from './session-tile-identity'

export interface TileHistoryGap {
  ownerRoute?: SessionOwnerRoute
  /** A snapshot read for this generation is in flight. */
  retrying: boolean
  runtimeId: string
}

/** Keyed by the tile's stored session id. */
export const $tileHistoryGaps = atom<ReadonlyMap<string, TileHistoryGap>>(new Map())

/** Bounded automatic retries after the first failure; the notice's button is the way out after that. */
export const TILE_SNAPSHOT_RETRY_DELAYS_MS: readonly number[] = [2_000, 10_000]

const inFlight = new Set<string>()

function sameRoute(left: SessionOwnerRoute | undefined, right: SessionOwnerRoute | undefined): boolean {
  return left === right || Boolean(left && right && sameSessionOwner(left, right))
}

type TileGeneration = Pick<SessionTile, 'ownerRoute' | 'runtimeId' | 'storedSessionId'>

function sameGeneration(tile: TileGeneration | undefined, gap: TileHistoryGap | undefined): boolean {
  return Boolean(tile && gap && tile.runtimeId === gap.runtimeId && sameRoute(tile.ownerRoute, gap.ownerRoute))
}

/** The gap a tile should show: only one recorded under its current runtime and owner. */
export function visibleTileHistoryGap(
  tile: TileGeneration | undefined,
  gaps: ReadonlyMap<string, TileHistoryGap>
): TileHistoryGap | null {
  const gap = tile ? gaps.get(tile.storedSessionId) : undefined

  return gap && sameGeneration(tile, gap) ? gap : null
}

function writeGap(storedSessionId: string, gap: TileHistoryGap | null): void {
  const current = $tileHistoryGaps.get()

  if (!gap && !current.has(storedSessionId)) {
    return
  }

  const next = new Map(current)

  if (gap) {
    next.set(storedSessionId, gap)
  } else {
    next.delete(storedSessionId)
  }

  $tileHistoryGaps.set(next)
}

function liveTile(generation: TileGeneration): SessionTile | undefined {
  const tile = $sessionTiles.get().find(candidate => candidate.storedSessionId === generation.storedSessionId)

  return tile && tile.runtimeId === generation.runtimeId && sameRoute(tile.ownerRoute, generation.ownerRoute)
    ? tile
    : undefined
}

function scheduleRetry(generation: TileGeneration, attempt: number): void {
  const delay = TILE_SNAPSHOT_RETRY_DELAYS_MS[attempt]

  if (delay === undefined) {
    return
  }

  setTimeout(() => {
    const tile = liveTile(generation)

    // Only while this generation still shows the gap: a manual retry that
    // recovered, a rebind or a closed tile all end the schedule.
    if (tile && sameGeneration(tile, $tileHistoryGaps.get().get(tile.storedSessionId))) {
      void recoverTileSnapshot(tile, attempt + 1)
    }
  }, delay)
}

/**
 * Re-read the tile's authoritative snapshot under its current owner and
 * runtime. True once the snapshot landed (the marker is cleared); false when
 * it failed (the marker is set and a bounded retry scheduled) or did not run.
 */
export async function recoverTileSnapshot(tile: SessionTile, attempt = 0): Promise<boolean> {
  const { ownerRoute, runtimeId, storedSessionId } = tile
  const delegate = sessionTileDelegate()

  if (!runtimeId || !delegate || inFlight.has(storedSessionId)) {
    return false
  }

  const generation: TileGeneration = { ownerRoute, runtimeId, storedSessionId }
  const shown = $tileHistoryGaps.get().get(storedSessionId)

  inFlight.add(storedSessionId)

  if (sameGeneration(generation, shown)) {
    writeGap(storedSessionId, { ownerRoute, retrying: true, runtimeId })
  }

  try {
    const recoveredRuntimeId = await delegate.resumeTile(storedSessionId, { authoritativeSnapshot: true })

    if (liveTile(generation)) {
      writeGap(storedSessionId, null)

      if (recoveredRuntimeId !== runtimeId) {
        patchSessionTile(storedSessionId, { runtimeId: recoveredRuntimeId })
      }
    }

    return true
  } catch {
    if (!liveTile(generation)) {
      return false
    }

    writeGap(storedSessionId, { ownerRoute, retrying: false, runtimeId })
    scheduleRetry(generation, attempt)

    return false
  } finally {
    inFlight.delete(storedSessionId)
  }
}

// A rebind, owner change or closed tile retires its marker: the next
// generation's resume re-reads the transcript on its own.
$sessionTiles.listen(tiles => {
  const gaps = $tileHistoryGaps.get()

  if (gaps.size === 0) {
    return
  }

  const kept = new Map(
    [...gaps].filter(([storedSessionId, gap]) =>
      sameGeneration(
        tiles.find(tile => tile.storedSessionId === storedSessionId),
        gap
      )
    )
  )

  if (kept.size !== gaps.size) {
    $tileHistoryGaps.set(kept)
  }
})
