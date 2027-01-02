import { ambientOwnerConnectionId, type ProfileScope } from '@/api/client'

import { captureSettleWatermark } from '../use-session-actions/settled-turns'

/**
 * Single-flight guard for `session.resume`, keyed by backend connection + STORED id.
 *
 * After sleep/wake or a reconnect, many independent surfaces discover the same
 * dead runtime at once — submit recovery, slash/rewind recovery, tile resumes,
 * the route resolver — and each used to fire its own `session.resume` for the
 * same durable conversation. The gateway happily mints a runtime per call and
 * the losers become orphans for the reaper (#91276 storm).
 *
 * Module-level so EVERY call site in the window shares one in-flight promise
 * per stored id, no matter which hook instance it lives in. All participating
 * callers resolve to a `session.resume`-shaped response (an object carrying
 * `session_id`); joiners receive whatever the winning call returns.
 *
 * The key is the CONNECTION, not the profile: a stored id is unique within one
 * backend's state.db but two registry backends can hold the same id, so their
 * flights must stay apart. Callers that pass no scope (submit/rewind recovery,
 * the route resolver) dial the ambient socket, as does a bare-profile owner, so
 * both fold onto the ambient connection and still coalesce with a scoped
 * foreground resume of the same runtime under any profile.
 */

function flightConnectionId(scope?: ProfileScope): string {
  const explicit = scope && typeof scope === 'object' ? (scope.connectionId ?? '').trim() : ''

  return explicit || ambientOwnerConnectionId() || ''
}

interface SessionResumeFlight {
  includesMessages: boolean
  promise: Promise<unknown>
  /** A pending lightweight answer remains eligible for retries, never for history. */
  predecessor?: SessionResumeFlight
  /** Monotonic settle watermark captured when this flight started. */
  settleWatermark: number
  /** False while a queued follow-up still waits for the flight before it. */
  started: boolean
}

/** A flight's promise carries the watermark every caller sharing its answer must use. */
export type ResumeFlightPromise<T> = Promise<T> & { readonly settleWatermark: number }

function withSettleWatermark<T>(promise: Promise<T>, settleWatermark: number): ResumeFlightPromise<T> {
  return Object.assign(promise, { settleWatermark })
}

const _inFlightResumeByStoredSessionId = new Map<string, SessionResumeFlight>()

// Resolved when a `fresh` caller supersedes whatever is in flight for a key.
// Callers queued behind a flight (message-bearing follow-ups) race it against
// that flight settling, so a replaced request that never answers cannot hold
// them for its whole timeout.
const _supersededByKey = new Map<string, { promise: Promise<void>; resolve: () => void }>()

function supersededSignal(flightKey: string): Promise<void> {
  let signal = _supersededByKey.get(flightKey)

  if (!signal) {
    let resolve: () => void = () => undefined
    const promise = new Promise<void>(done => {
      resolve = done
    })
    signal = { promise, resolve }
    _supersededByKey.set(flightKey, signal)
  }

  return signal.promise
}

/** The first of two requests to resolve; rejects only when both reject (with
 *  the newer error), so a slow valid answer is never thrown away. */
function firstAnswer<T>(older: Promise<T>, newer: Promise<T>): Promise<T> {
  return new Promise<T>((resolve, reject) => {
    let failures = 0

    const fail = (error: unknown, isNewer: boolean) => {
      failures += 1

      if (failures === 2) {
        reject(isNewer ? error : newerError)
      }
    }

    let newerError: unknown

    older.then(resolve, error => fail(error, false))
    newer.then(resolve, error => {
      newerError = error
      fail(error, true)
    })
  })
}

function supersedeFlights(flightKey: string): void {
  _supersededByKey.get(flightKey)?.resolve()
  _supersededByKey.delete(flightKey)
}

/** Test seam: how many sessions still hold a supersede signal. */
export function _supersedeSignalCountForTests(): number {
  return _supersededByKey.size
}

function retryAnswer<T>(
  flight: SessionResumeFlight | undefined,
  needsHistory = false
): { promise: Promise<T>; settleWatermark: number } | undefined {
  if (!flight || (needsHistory && !flight.includesMessages)) {
    return undefined
  }

  const answer = flight.promise as Promise<T>

  if (flight.predecessor && !needsHistory) {
    return {
      promise: firstAnswer(flight.predecessor.promise as Promise<T>, answer),
      settleWatermark: Math.min(flight.predecessor.settleWatermark, flight.settleWatermark)
    }
  }

  return { promise: answer, settleWatermark: flight.settleWatermark }
}

export function singleFlightSessionResume<T>(
  storedSessionId: string,
  run: () => Promise<T>,
  options?: { fresh?: boolean; requiresMessages?: boolean; scope?: ProfileScope }
): ResumeFlightPromise<T> {
  const flightKey = JSON.stringify([flightConnectionId(options?.scope), storedSessionId])
  const settleWatermark = captureSettleWatermark()
  // A `fresh` caller (stall re-attach or a manual Retry) must not wait out a
  // request that may have stopped answering, but on a slow-but-working
  // gateway that request is still the best bet: discarding its valid answer
  // to wait for a newer one is a self-inflicted timeout that compounds under
  // load. So a fresh caller races its own request against the one in flight
  // and takes whichever answers first; it also releases anyone queued behind
  // the old flight.
  const replaced = options?.fresh ? _inFlightResumeByStoredSessionId.get(flightKey) : undefined

  if (options?.fresh) {
    supersedeFlights(flightKey)
  }

  // A message-bearing follow-up was queued behind the stalled request and has
  // not been sent: the release above sends it now, and its snapshot is a
  // superset of what this caller needs, so join it instead of sending a
  // second request. The request it was queued behind is still in flight and
  // may yet answer validly: take whichever of the two succeeds first, so a
  // failing follow-up cannot cost this caller the original answer.
  const prior = retryAnswer<T>(replaced, options?.requiresMessages)

  if (prior && !replaced?.started) {
    return withSettleWatermark(prior.promise, prior.settleWatermark)
  }

  const existing = options?.fresh ? undefined : _inFlightResumeByStoredSessionId.get(flightKey)

  if (existing && (!options?.requiresMessages || existing.includesMessages)) {
    return withSettleWatermark(existing.promise as Promise<T>, existing.settleWatermark)
  }

  // Promise.resolve().then(run) tolerates run() being synchronous, returning a
  // bare value, or throwing synchronously (test doubles and legacy callers do
  // all three) — a raw run().finally() would crash on a non-promise return.
  // A message-bearing caller cannot join an omitted-message flight. Queue one
  // follow-up behind it instead: this preserves same-session ordering while
  // still letting all later callers join the stronger queued snapshot.
  const ready = existing
    ? Promise.race([
        existing.promise.then(
          () => undefined,
          () => undefined
        ),
        supersededSignal(flightKey)
      ])
    : Promise.resolve()

  const attempt = ready.then(() => {
    flight.started = true

    return run()
  })
  const answered = prior ? firstAnswer(prior.promise, attempt) : attempt
  const flightWatermark = prior ? Math.min(prior.settleWatermark, settleWatermark) : settleWatermark

  const promise = answered
    .catch(error => {
      // A failed history read does not retire a still-pending lightweight request.
      if (flight.predecessor && _inFlightResumeByStoredSessionId.get(flightKey) === flight) {
        _inFlightResumeByStoredSessionId.set(flightKey, flight.predecessor)
      }
      throw error
    })
    .finally(() => {
      const current = _inFlightResumeByStoredSessionId.get(flightKey)
      if (current?.predecessor === flight) {
        current.predecessor = undefined
      }
      if (current === flight) {
        _inFlightResumeByStoredSessionId.delete(flightKey)
        // Nothing is queued behind a settled current flight: drop its signal
        // so per-session entries do not accumulate.
        _supersededByKey.delete(flightKey)
      }
    })

  const flight: SessionResumeFlight = {
    includesMessages: options?.requiresMessages === true,
    predecessor: existing,
    promise,
    settleWatermark: flightWatermark,
    started: !existing
  }

  _inFlightResumeByStoredSessionId.set(flightKey, flight)

  return withSettleWatermark(promise, flightWatermark)
}

/**
 * Adopt-or-reuse cache for recovered runtimes a drift-abort walked away from.
 *
 * A recovery resume can succeed while the caller's drift check says the user
 * moved on (SessionRecoveryAborted). The freshly-minted runtime is REAL and
 * registered on the gateway; abandoning the id client-side strands it for the
 * orphan reaper AND makes the next action for the same stored session mint yet
 * another runtime. When adoption (rebinding the caller's runtime ref via
 * onRecovered/onRuntimeRecovered) is wrong — the user is elsewhere — record it
 * here so the next resume-shaped action reuses it instead of re-minting.
 */
const _recoveredRuntimeByStoredSessionId = new Map<string, string>()

export function registerRecoveredRuntime(storedSessionId: string, runtimeId: string): void {
  if (storedSessionId && runtimeId) {
    _recoveredRuntimeByStoredSessionId.set(storedSessionId, runtimeId)
  }
}

/**
 * Consume a previously-abandoned recovered runtime for this stored session.
 * Take-semantics: the entry is removed so a dead cached id can only cost one
 * bounded retry, never a loop. `deadRuntimeId` skips (and drops) the entry
 * when the caller already knows that exact runtime is dead.
 */
export function takeRecoveredRuntime(storedSessionId: string, deadRuntimeId?: null | string): string | undefined {
  const cached = _recoveredRuntimeByStoredSessionId.get(storedSessionId)

  if (cached === undefined) {
    return undefined
  }

  _recoveredRuntimeByStoredSessionId.delete(storedSessionId)

  return deadRuntimeId && cached === deadRuntimeId ? undefined : cached
}

/** Test seam: reset all module-level single-flight/recovery state. */
export function clearSingleFlightSessionResumeState(): void {
  _supersededByKey.clear()
  _inFlightResumeByStoredSessionId.clear()
  _recoveredRuntimeByStoredSessionId.clear()
}
