import { GatewayTransportError } from '@hermes/shared'

import { canonicalSessionKey } from './canonical-protocol'

/**
 * Marks the `session.interrupt` params of a person's Stop (the chat's and a tile's `cancelRun`). Only
 * those are bound to the clicked run and buffered across a reconnect: a delete, a rewind's
 * interrupt-first, `/stop` or a bot round keeps the send-time fence and is never replayed. A symbol key
 * never reaches the wire (JSON ignores it) yet survives the routing layers' `{ ...params }` spreads.
 */
export const USER_STOP: unique symbol = Symbol('hermes.userStop')

/** The click's own params when a routing layer already bound the Stop on its owning client
 *  (`HermesGateway.pinRoutedStop`), else null. */
export function stopPin(params: Record<string, unknown>): null | object {
  const pin = (params as Record<PropertyKey, unknown>)[USER_STOP]

  return pin && typeof pin === 'object' ? pin : null
}

/**
 * Kept only in memory while the client stays open: never persisted to disk, never replayed onto a
 * newer execution generation or an already-finished run, and never used for approvals or clarify answers.
 */
export interface BoundPendingStop {
  sessionId: string
  profile: string
  executionGeneration: number
  // The routed `session.interrupt` params, fenced to `executionGeneration`, that a resend sends.
  params: Record<string, unknown>
  // The profile the Stop's request named (`default` for none), before client routing. A queue Resume
  // releases the hold only of a Stop that named its profile: a redial resets the routes, not this.
  requestedProfile: string
}

/** The fence fields of an attach snapshot (`session.resume` / `create` / `activate`). */
export interface AttachSnapshotFence {
  execution_generation?: unknown
  running?: unknown
}

export function isTransientStopFailure(error: unknown): boolean {
  if (error instanceof GatewayTransportError) {
    return true
  }

  const reason = (error as { data?: { reason?: unknown } } | null | undefined)?.data?.reason

  return reason === 'runtime_draining'
}

const keyOf = (stop: BoundPendingStop) => canonicalSessionKey(stop.sessionId, stop.profile)

export class PendingStopBuffer {
  private readonly pending = new Map<string, BoundPendingStop>()
  // The newest Stop sent per session: an older attempt's late failure must not replace it.
  private readonly latest = new Map<string, BoundPendingStop>()
  // Per Stop, not per session: a superseded resend settling late cannot release a newer one's claim.
  private readonly inFlight = new Set<BoundPendingStop>()
  // The app's transport retry re-enters begin() with the Stop its click captured.
  private readonly begun = new WeakSet<BoundPendingStop>()
  // Per session and requested profile, the held Stops clicked since its last queue Resume: tracked at
  // capture, so a Resume also covers a click still awaiting its route and one a newer click displaced.
  private readonly holds = new Map<string, WeakSet<BoundPendingStop>>()

  /** Records a just-captured Stop's `hold_queue`, which only a later queue Resume releases. */
  trackHold(stop: BoundPendingStop): void {
    if (stop.params.hold_queue !== true) {
      return
    }

    const key = canonicalSessionKey(stop.sessionId, stop.requestedProfile)
    const group = this.holds.get(key) ?? new WeakSet<BoundPendingStop>()

    group.add(stop)
    this.holds.set(key, group)
  }

  /** The params a send of this Stop carries: without its hold once the person resumed the queue. */
  paramsForSend(stop: BoundPendingStop): Record<string, unknown> {
    const group = this.holds.get(canonicalSessionKey(stop.sessionId, stop.requestedProfile))

    if (stop.params.hold_queue !== true || group?.has(stop)) {
      return stop.params
    }

    // The queue resumed, but this is still a person's Stop on a hold-capable owner.
    return { ...stop.params, hold_queue: false }
  }

  /** A new Stop supersedes the one buffered for its session, so the attach it may trigger sends only it.
   *  A retry of a Stop that a newer one, or the client's own close(), superseded changes nothing. */
  begin(stop: BoundPendingStop): void {
    const key = keyOf(stop)

    if (this.begun.has(stop) && this.latest.get(key) !== stop) {
      return
    }

    this.begun.add(stop)
    this.pending.delete(key)
    this.latest.set(key, stop)
  }

  /** The app's transport retry of a Stop already sent once, not a fresh click. */
  isRetry(stop: BoundPendingStop): boolean {
    return this.begun.has(stop)
  }

  remember(stop: BoundPendingStop): void {
    const key = keyOf(stop)

    if (this.latest.get(key) === stop) {
      this.pending.set(key, stop)
    }
  }

  /** A Stop that could not bind supersedes the Stop buffered for its own owner only: the same
   *  session ID under another profile is another run. */
  forgetSession(sessionId: unknown, profile: unknown): void {
    const key = canonicalSessionKey(sessionId, profile)

    this.latest.delete(key)
    this.pending.delete(key)
  }

  /** The person resumed the queue: no send of a Stop clicked before it may hold that queue again. */
  releaseHold(sessionId: unknown, requestedProfile: unknown): void {
    this.holds.delete(canonicalSessionKey(sessionId, requestedProfile))
  }

  /**
   * Returns the bound Stop to send ONLY when the snapshot proves the exact same execution generation
   * is still running (and no delivery is already in flight for it). Any other snapshot (a different
   * generation or a non-running session) discards the Stop so it can never hit a later turn.
   */
  claimForSnapshot(sessionId: string, profile: unknown, snapshot: AttachSnapshotFence): BoundPendingStop | null {
    const key = canonicalSessionKey(sessionId, profile)
    const entry = this.pending.get(key)

    if (!entry) {
      return null
    }

    if (snapshot.execution_generation !== entry.executionGeneration || snapshot.running !== true) {
      this.pending.delete(key)

      return null
    }

    if (this.inFlight.has(entry)) {
      return null
    }

    this.inFlight.add(entry)

    return entry
  }

  /** A resend that failed on transport or while draining stays buffered; any other outcome retires it.
   *  A newer Stop buffered for the session meanwhile stays, with its own `hold_queue`. */
  finishDelivery(stop: BoundPendingStop, error?: unknown): void {
    const key = keyOf(stop)

    this.inFlight.delete(stop)

    if (!isTransientStopFailure(error) && this.pending.get(key) === stop) {
      this.pending.delete(key)
    }
  }

  has(sessionId: string, profile?: unknown): boolean {
    return this.pending.has(canonicalSessionKey(sessionId, profile))
  }

  clear(): void {
    this.holds.clear()
    this.pending.clear()
    this.latest.clear()
    this.inFlight.clear()
  }
}
