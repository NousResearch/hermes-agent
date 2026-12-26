// Turn ids and the provider log they are matched in, shared by every perf scenario.
//
// Legs of one rig share a single fake provider (scripts/desktop_rig/rig.py) and its requests.jsonl,
// and may start a scenario in the same millisecond, so a clock alone is not an id: each run adds
// random bytes. An id is minted once per turn and kept when the answer is retried; the log's latest
// line for it is the answer the window painted. The id fits the provider's TURN_TAG
// ([A-Za-z0-9_-]{1,64}).

import { randomBytes } from 'node:crypto'
import { existsSync, readFileSync } from 'node:fs'

/** A run id no other run mints, even in the same millisecond: `<prefix><ms base36><8 hex>`. */
export function newRunId(prefix) {
  return `${prefix}${Date.now().toString(36)}${randomBytes(4).toString('hex')}`
}

/** The n-th turn of a run. */
export const turnId = (runId, n) => `${runId}-${n}`

/**
 * The model's completion (epoch ms) of `turn`'s `replay` request from the provider log, or null.
 * A malformed line throws: a corrupted log is reported, never read around. Only newline-terminated
 * lines count: the provider (a threaded server shared by legs) may be appending while this reads, and
 * a line it has not finished writing yet is not corruption. The turn's latest line must carry a finite
 * numeric `done_t`; one that does not (incomplete, null, a string) is no completion, never NaN.
 */
export function completionAt(providerLog, turn, replay) {
  if (!providerLog || !existsSync(providerLog)) {
    return null
  }

  const entry = readFileSync(providerLog, 'utf8')
    .split('\n')
    .slice(0, -1) // the segment after the last newline is a line still being written (or empty)
    .filter(line => line.trim())
    .map(line => JSON.parse(line))
    .findLast(e => e.replay === replay && e.turn === turn)

  return entry && typeof entry.done_t === 'number' && Number.isFinite(entry.done_t) ? entry.done_t * 1000 : null
}
