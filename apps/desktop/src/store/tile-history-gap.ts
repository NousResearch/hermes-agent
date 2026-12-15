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

/** Bounded automatic retries after a failure; the notice's button is the way out after that. */
export const TILE_SNAPSHOT_RETRY_DELAYS_MS: readonly number[] = [2_000, 10_000]

type TileGeneration = Pick<SessionTile, 'ownerRoute' | 'runtimeId' | 'storedSessionId'>

/**
 * The one recovery a tile generation owns: its pending retry timer, whether a
 * read is in flight and how many automatic retries it has used. A different
 * generation for the same stored id replaces the record, so a stale read or
 * timer can recognise itself (`records.get(id) !== record`) and stand down.
 */
interface RecoveryRecord {
  attempt: number
  generation: TileGeneration
  reading: boolean
  timer?: ReturnType<typeof setTimeout>
}

const records = new Map<string, RecoveryRecord>()

function sameRoute(left: SessionOwnerRoute | undefined, right: SessionOwnerRoute | undefined): boolean {
  return left === right || Boolean(left && right && sameSessionOwner(left, right))
}

function sameGeneration(tile: TileGeneration | undefined, gap: Omit<TileGeneration, 'storedSessionId'> | undefined): boolean {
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

  return tile && sameGeneration(tile, generation) ? tile : undefined
}

function retire(storedSessionId: string): void {
  const record = records.get(storedSessionId)

  if (record) {
    clearTimeout(record.timer)
    records.delete(storedSessionId)
  }
}

/** This generation's record, replacing (and silencing) one left by an earlier generation. */
function recordFor(generation: TileGeneration): RecoveryRecord {
  const existing = records.get(generation.storedSessionId)

  if (existing && sameGeneration(generation, existing.generation)) {
    return existing
  }

  retire(generation.storedSessionId)

  const record: RecoveryRecord = { attempt: 0, generation, reading: false }

  records.set(generation.storedSessionId, record)

  return record
}

const current = (record: RecoveryRecord) => records.get(record.generation.storedSessionId) === record

function scheduleRetry(record: RecoveryRecord): void {
  const delay = TILE_SNAPSHOT_RETRY_DELAYS_MS[record.attempt]

  if (delay === undefined) {
    return
  }

  record.timer = setTimeout(() => {
    record.timer = undefined

    if (current(record) && liveTile(record.generation)) {
      record.attempt += 1
      void readSnapshot(record)
    }
  }, delay)
}

async function readSnapshot(record: RecoveryRecord): Promise<boolean> {
  const delegate = sessionTileDelegate()
  const { ownerRoute, runtimeId, storedSessionId } = record.generation

  if (!runtimeId || !delegate || record.reading) {
    return false
  }

  record.reading = true

  if (sameGeneration(record.generation, $tileHistoryGaps.get().get(storedSessionId))) {
    writeGap(storedSessionId, { ownerRoute, retrying: true, runtimeId })
  }

  try {
    const recoveredRuntimeId = await delegate.resumeTile(storedSessionId, { authoritativeSnapshot: true })

    if (!current(record)) {
      return false
    }

    retire(storedSessionId)

    if (liveTile(record.generation)) {
      writeGap(storedSessionId, null)

      if (recoveredRuntimeId !== runtimeId) {
        patchSessionTile(storedSessionId, { runtimeId: recoveredRuntimeId })
      }
    }

    return true
  } catch {
    if (!current(record) || !liveTile(record.generation)) {
      return false
    }

    writeGap(storedSessionId, { ownerRoute, retrying: false, runtimeId })
    scheduleRetry(record)

    return false
  } finally {
    record.reading = false
  }
}

/**
 * Re-read the tile's authoritative snapshot under its current owner and
 * runtime. A call (a new replay gap or the notice's Reload history) replaces
 * any pending automatic retry and restarts the bounded schedule. True once the
 * snapshot landed (the marker is cleared); false when it failed (the marker is
 * set and a retry scheduled), was already in flight, or did not run.
 */
export function recoverTileSnapshot(tile: SessionTile): Promise<boolean> {
  const record = recordFor({ ownerRoute: tile.ownerRoute, runtimeId: tile.runtimeId, storedSessionId: tile.storedSessionId })

  if (record.reading) {
    return Promise.resolve(false)
  }

  clearTimeout(record.timer)
  record.timer = undefined
  record.attempt = 0

  return readSnapshot(record)
}

// A rebind, owner change or closed tile retires its marker and recovery: the
// next generation's resume re-reads the transcript on its own.
$sessionTiles.listen(tiles => {
  const live = (storedSessionId: string) => tiles.find(tile => tile.storedSessionId === storedSessionId)

  for (const [storedSessionId, record] of records) {
    if (!sameGeneration(live(storedSessionId), record.generation)) {
      retire(storedSessionId)
    }
  }

  const gaps = $tileHistoryGaps.get()

  if (gaps.size === 0) {
    return
  }

  const kept = new Map([...gaps].filter(([storedSessionId, gap]) => sameGeneration(live(storedSessionId), gap)))

  if (kept.size !== gaps.size) {
    $tileHistoryGaps.set(kept)
  }
})
