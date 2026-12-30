/**
 * When this renderer last settled a turn of each runtime session on screen
 * (message.complete), so a resume that was in flight meanwhile can tell its
 * snapshot is older than the reply on screen (resume-reconcile.ts). Bounded: a
 * resume only asks about the seconds its own RPC was in flight.
 *
 * A settle counts only when the view was bound to that runtime as it landed. A
 * cold resume unbinds the view until its RPC answers, so a `message.complete`
 * arriving in that window settles the runtime's state but never reaches the
 * screen. The view still holds the partial reply then, and keeping it would
 * freeze the reply at its first chunk.
 */

const settledAt = new Map<string, number>()
// Settles of every session, on screen or not. A resume attaches its viewer
// before its awaited reads, so a `message.complete` / idle `session.info` can
// land while the view is still unbound; the start-of-RPC watermark below must
// see those too. `seq` is monotonic so same-millisecond settles and backward
// clock jumps cannot hide a completion from an in-flight resume.
const settledAnywhereAt = new Map<string, { at: number; seq: number }>()
let settleSeq = 0
const MAX_TRACKED_SESSIONS = 64
// A resume only asks about the seconds its RPC was in flight, so older entries
// can go — but never a recent one: unrelated background settles must not evict
// the session an in-flight resume is watching.
const SETTLE_RETENTION_MS = 10 * 60 * 1000

function recordSettledAt(runtimeSessionId: string, at: number): void {
  settledAt.delete(runtimeSessionId)
  settledAt.set(runtimeSessionId, at)

  if (settledAt.size > MAX_TRACKED_SESSIONS) {
    settledAt.delete(settledAt.keys().next().value as string)
  }
}

function recordSettledAnywhere(runtimeSessionId: string, at: number): void {
  settleSeq += 1
  settledAnywhereAt.delete(runtimeSessionId)
  settledAnywhereAt.set(runtimeSessionId, { at, seq: settleSeq })

  if (settledAnywhereAt.size > MAX_TRACKED_SESSIONS) {
    for (const [key, settled] of settledAnywhereAt) {
      if (at - settled.at > SETTLE_RETENTION_MS) {
        settledAnywhereAt.delete(key)
      }
    }
  }
}

export function noteTurnSettled(runtimeSessionId: string, onView: boolean, at = Date.now()): void {
  recordSettledAnywhere(runtimeSessionId, at)

  if (onView) {
    recordSettledAt(runtimeSessionId, at)
  }
}

/** Test-only: the maps outlive a case, so a settle from one test would satisfy
 *  another's `since` watermark once fake timers hand the next case an earlier
 *  clock. */
export function _resetSettledTurnsForTests(): void {
  settledAt.clear()
  settledAnywhereAt.clear()
  settleSeq = 0
}

/** Monotonic watermark for a resume: only settles recorded after this count
 *  belong to the resume's in-flight window. */
export function captureSettleWatermark(): number {
  return settleSeq
}

/** Whether a turn of this runtime session settled on screen at or after `sinceMs`. */
export function turnSettledSince(runtimeSessionId: string, sinceMs: number): boolean {
  return (settledAt.get(runtimeSessionId) ?? -Infinity) >= sinceMs
}

/**
 * Whether any view — bound or not — settled a turn of this runtime session
 * after `sinceWatermark`. Callers capture `captureSettleWatermark()` before
 * starting the resume RPC so a settle that lands while the resume is in
 * flight is not lost.
 */
export function turnSettledSinceAnyView(runtimeSessionId: string, sinceWatermark: number): boolean {
  return (settledAnywhereAt.get(runtimeSessionId)?.seq ?? 0) > sinceWatermark
}

/** Resolve running state after a resume: if a turn settled since the RPC started,
 *  trust the runtime's current live `busy` flag (false when idle, true if a successor started). */
export function settledRunning(
  completedSinceResume: () => boolean,
  liveBusy: boolean | undefined,
  resumedRunning: boolean
): boolean {
  return completedSinceResume() ? Boolean(liveBusy) : resumedRunning
}
