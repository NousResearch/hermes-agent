// A "session genuinely doesn't exist" failure (deleted, or an id from a wiped /
// rotated backend) — the REST transcript 404s with `Session not found`. Distinct
// from a transient/wedged backend (ECONNREFUSED, timeout), which must still
// retry rather than discard the id.
export function isSessionGoneError(err: unknown): boolean {
  const message = err instanceof Error ? err.message : String(err ?? '')

  return message.includes('404') || /session not found/i.test(message)
}

/**
 * What to do when a resume's RPC and REST fallback BOTH came back
 * gone-looking (#88540).
 *
 * A 404 is only proof of deletion when it came from the backend that owns
 * the session. During (or moments after) a profile/connection switch the
 * request can land on a backend that has never heard of the id — the
 * cross-profile Bots-pane open is the reproducer: the route is written
 * correctly, the resume races the gateway swap, both lookups 404 on the
 * wrong backend, and the "genuinely gone" branch yanks the window to the
 * blank new-chat route while the target session is perfectly alive.
 *
 * `'retry'` keeps the route and arms the bounded auto-retry (which re-runs
 * the resume once the swap settles); `'draft'` is reserved for a session
 * that is verifiably gone in calm conditions.
 */
export function goneSessionVerdict(options: {
  /** The session was created by this window in this run — never discard. */
  createdThisRun: boolean
  /** A post-failure re-resolve still finds the row on SOME profile. */
  stillListed: boolean
  /** A profile swap or connection switch is in flight (or just targeted). */
  switchInFlight: boolean
}): 'draft' | 'retry' {
  return options.createdThisRun || options.stillListed || options.switchInFlight ? 'retry' : 'draft'
}

/**
 * The busy value a resume/activate response should land with (#70449).
 *
 * `running` in a `session.activate` / `session.resume` payload is a snapshot
 * taken when the RPC was issued. A turn that started — or streamed — after
 * that snapshot has already marked the runtime busy in the live cache, so a
 * stale `running: false` must never rewind it: that is exactly how opening an
 * in-progress chat cleared its working indicator while the agent was still
 * going. Preserving the newer live busy is safe, because the turn's own
 * terminal signal (running:false via session.info / the settle path) remains
 * the only authority that ends it, and the background-sync reaper clears
 * truly lost turns.
 *
 * A snapshot that says `running: true` adopts a live turn — unless that very
 * turn settled while the RPC was in flight (#158118). Its terminal events were
 * consumed then, so nothing is left to clear a busy/turnStartedAt re-armed from
 * the stale snapshot: the activity row and its timer tick under a finished
 * reply. `settledWhileInFlight` is that case; a newer turn still wins via
 * `liveBusy`.
 */
export function resolveResumedBusy(
  snapshotRunning: boolean | null | undefined,
  liveBusy: boolean,
  settledWhileInFlight = false
): boolean {
  return (Boolean(snapshotRunning) && !settledWhileInFlight) || liveBusy
}

/** The turn the request started under ended before its response landed. */
export const turnSettledWhileInFlight = (
  baseline: { busy?: boolean } | undefined,
  latest: { busy?: boolean } | undefined
): boolean => Boolean(baseline?.busy) && !latest?.busy

interface TurnClock {
  busy?: boolean
  turnLive?: boolean
  turnStartedAt?: null | number
}

/**
 * The busy value a warm `session.activate` lands with. A cleared clarify plus a
 * snapshot `running: false` ends the turn, unless a newer turn went live while
 * the RPC was in flight (#70449); otherwise resolveResumedBusy decides.
 */
export function activatedBusy(options: {
  baseline: TurnClock
  clarifyCleared: boolean
  fallbackBusy: boolean
  latest: TurnClock | undefined
  snapshotRunning: boolean | null | undefined
}): boolean {
  const { baseline, clarifyCleared, fallbackBusy, latest, snapshotRunning } = options

  const busyChangedWhileActivating = Boolean(
    latest?.busy && (latest.turnStartedAt !== baseline.turnStartedAt || (latest.turnLive && !baseline.turnLive))
  )

  if (clarifyCleared && snapshotRunning === false && !busyChangedWhileActivating) {
    return false
  }

  return resolveResumedBusy(
    snapshotRunning ?? fallbackBusy,
    Boolean(latest?.busy),
    turnSettledWhileInFlight(baseline, latest)
  )
}
