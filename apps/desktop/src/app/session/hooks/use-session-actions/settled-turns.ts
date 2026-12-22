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

const settledAt = new Map<string, { paintedAt?: number }>()
const MAX_TRACKED_SESSIONS = 64

export function noteTurnSettled(runtimeSessionId: string, onView: boolean, at = Date.now()): void {
  const prev = settledAt.get(runtimeSessionId)
  settledAt.delete(runtimeSessionId)
  settledAt.set(
    runtimeSessionId,
    onView ? { paintedAt: at } : prev?.paintedAt !== undefined ? { paintedAt: prev.paintedAt } : {}
  )

  if (settledAt.size > MAX_TRACKED_SESSIONS) {
    settledAt.delete(settledAt.keys().next().value as string)
  }
}

/** Whether a turn of this runtime session settled on screen at or after `sinceMs`. */
export function turnSettledSince(runtimeSessionId: string, sinceMs: number): boolean {
  return (settledAt.get(runtimeSessionId)?.paintedAt ?? -Infinity) >= sinceMs
}

/** Capture a per-runtime completion fence before an async post-attach read. Even an off-screen
 *  `message.complete` supersedes the attach's stale `running: true` bit, without claiming the
 *  reply painted on screen. */
export function captureCompletionFence(id: string): () => boolean {
  const before = settledAt.get(id)

  return () => {
    const latest = settledAt.get(id)

    return latest !== undefined && latest !== before
  }
}

/** Resolve running state after an async post-attach read: if a turn completed since attach,
 *  trust the runtime's current live `busy` flag (false when idle, true if a successor started). */
export function settledRunning(
  completedSinceAttach: () => boolean,
  liveBusy: boolean | undefined,
  resumedRunning: boolean
): boolean {
  return completedSinceAttach() ? Boolean(liveBusy) : resumedRunning
}
