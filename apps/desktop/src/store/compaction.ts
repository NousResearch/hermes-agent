import { atom, computed } from 'nanostores'

// A summary can start well into a turn. Keep its first observed start with
// the session so repeated status frames and transcript remounts don't reset it.
interface Compaction {
  since: number
}

const keyFor = (sessionId: string | null | undefined): string => sessionId ?? ''
const hasSession = (sessions: Record<string, Compaction>, key: string): boolean => Object.hasOwn(sessions, key)

export const $compactingSessions = atom<Record<string, Compaction>>({})

export function sessionCompaction(sessionId: null | string) {
  const key = keyFor(sessionId)

  return computed($compactingSessions, sessions => (hasSession(sessions, key) ? sessions[key] : undefined))
}

/** Is `sessionId` compacting? Per-session because a transcript may be a tile,
 *  and a tile must never wear the primary chat's compaction state. */
export function sessionCompacting(sessionId: null | string) {
  return computed($compactingSessions, sessions => hasSession(sessions, keyFor(sessionId)))
}

export function setSessionCompacting(sessionId: string | null | undefined, active: boolean): void {
  const key = keyFor(sessionId)
  const sessions = $compactingSessions.get()

  if (active) {
    if (hasSession(sessions, key)) {
      return
    }

    $compactingSessions.set({ ...sessions, [key]: { since: Date.now() } })

    return
  }

  if (!hasSession(sessions, key)) {
    return
  }

  const next = { ...sessions }
  delete next[key]
  $compactingSessions.set(next)
}

// A manual /compress whose RPC answers `pending` (#97948) returns before the
// compute host is done, so the handler never reaches the branch that renders
// the summary. Claim the session here and let the `compacted`/`ready` edge
// announce the completion instead — that edge is the only one the client gets.
const deferredCompressSessions = new Set<string>()

export function markCompressDeferred(sessionId: string | null | undefined): void {
  deferredCompressSessions.add(keyFor(sessionId))
}

/** Consume the claim. True only for the first terminal edge, so a later
 *  auto-compaction on the same session cannot replay the notice. */
export function takeCompressDeferred(sessionId: string | null | undefined): boolean {
  return deferredCompressSessions.delete(keyFor(sessionId))
}

/** Clear compaction only when the gateway proves the turn resumed or ended. */
export function reconcileSessionCompacting(
  sessionId: string | null | undefined,
  _evidence: 'resumed' | 'terminal'
): void {
  setSessionCompacting(sessionId, false)
}
