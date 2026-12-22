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
const MAX_TRACKED_SESSIONS = 64

interface ActiveFenceToken {
  fired: boolean
}

const activeCompletionFences = new Map<string, Set<ActiveFenceToken>>()

export interface CompletionFence {
  (): boolean
  release(): void
}

export function noteTurnSettled(runtimeSessionId: string, onView: boolean, at = Date.now()): void {
  const fences = activeCompletionFences.get(runtimeSessionId)

  if (fences) {
    for (const token of fences) {
      token.fired = true
    }
  }

  if (!onView) {
    return
  }

  settledAt.delete(runtimeSessionId)
  settledAt.set(runtimeSessionId, at)

  if (settledAt.size > MAX_TRACKED_SESSIONS) {
    settledAt.delete(settledAt.keys().next().value as string)
  }
}

/** Whether a turn of this runtime session settled on screen at or after `sinceMs`. */
export function turnSettledSince(runtimeSessionId: string, sinceMs: number): boolean {
  return (settledAt.get(runtimeSessionId) ?? -Infinity) >= sinceMs
}

/** Capture a per-runtime completion fence before an async post-attach read. Stored
 *  separately from the bounded painted-timestamp map so unrelated background settles
 *  never evict an active resume fence; callers release it in `finally`. */
export function captureCompletionFence(id: string): CompletionFence {
  const token: ActiveFenceToken = { fired: false }
  let set = activeCompletionFences.get(id)

  if (!set) {
    set = new Set()
    activeCompletionFences.set(id, set)
  }

  set.add(token)

  const fence = (() => token.fired) as CompletionFence

  fence.release = () => {
    const current = activeCompletionFences.get(id)

    if (!current) {
      return
    }

    current.delete(token)

    if (current.size === 0) {
      activeCompletionFences.delete(id)
    }
  }

  return fence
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
