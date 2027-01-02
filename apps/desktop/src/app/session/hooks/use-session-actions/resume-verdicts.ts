// Anchored so only the failure's own status counts, not a port, duration, id or
// quoted upstream 404. Electron IPC drops `statusCode` and prefixes the message.
const HTTP_404_MESSAGE_RE =
  /^(?:error invoking remote method '[^']*': )?(?:error: )?(?:(?:http |request failed (?:with status code )?)404(?=$|[:\s])|404(?=$|:|\s+not found\b))/i

// A "session genuinely doesn't exist" failure (deleted, or an id from a wiped /
// rotated backend) — the REST transcript 404s with `Session not found`. Distinct
// from a transient/wedged backend (ECONNREFUSED, timeout), which must still
// retry rather than discard the id.
export function isSessionGoneError(err: unknown): boolean {
  const fields = (typeof err === 'object' && err !== null ? err : {}) as {
    message?: unknown
    status?: unknown
    statusCode?: unknown
  }
  const message =
    err instanceof Error
      ? err.message
      : typeof fields.message === 'string'
        ? fields.message
        : String(err ?? '')

  if (/session not found/i.test(message)) {
    return true
  }

  const httpStatus = [fields.statusCode, fields.status].find(value => typeof value === 'number')

  return httpStatus === undefined ? HTTP_404_MESSAGE_RE.test(message) : httpStatus === 404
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
 * A snapshot that says `running: true` always wins — adopting a live turn is
 * never stale.
 */
export function resolveResumedBusy(snapshotRunning: boolean | null | undefined, liveBusy: boolean): boolean {
  return Boolean(snapshotRunning) || liveBusy
}

/**
 * True when a runtime's live busy claim was newly armed while a resume or
 * activate RPC was in flight (#70449), as opposed to a stale pre-disconnect
 * `busy: true` already present before the RPC started (#159809).
 */
export function busyChangedDuringResume(
  latest:
    | {
        busy?: boolean
        streamId?: string | null
        streamTurnId?: string | null
        turnLive?: boolean
        turnStartedAt?: number | null
      }
    | null
    | undefined,
  baseline:
    | {
        busy?: boolean
        streamId?: string | null
        streamTurnId?: string | null
        turnLive?: boolean
        turnStartedAt?: number | null
      }
    | null
    | undefined
): boolean {
  if (!latest?.busy) {
    return false
  }

  if (!baseline?.busy) {
    return true
  }

  return (
    latest.turnStartedAt !== baseline.turnStartedAt ||
    Boolean(latest.turnLive && !baseline.turnLive) ||
    Boolean(latest.streamTurnId && latest.streamTurnId !== baseline.streamTurnId) ||
    Boolean(latest.streamId && latest.streamId !== baseline.streamId)
  )
}
