import { GatewayTransportError } from '@hermes/shared'

import { canonicalProfile, canonicalSessionKey } from './canonical-protocol'

/**
 * A Stop bound to the exact execution that was running when the user clicked Stop.
 *
 * Kept only in memory for an open client: never persisted to disk, never replayed onto a newer
 * execution generation or an already-finished run, and never used for approvals or clarify answers.
 */
export interface BoundPendingStop {
  sessionId: string
  profile: string
  wireProfile?: string
  executionGeneration: number
  holdQueue: boolean
}

export function isTransientStopFailure(error: unknown): boolean {
  if (error instanceof GatewayTransportError) {
    return true
  }

  const reason = (error as { data?: { reason?: unknown } } | null | undefined)?.data?.reason

  return reason === 'runtime_draining'
}

export class PendingStopBuffer {
  private readonly pending = new Map<string, BoundPendingStop>()
  private readonly inFlight = new Set<string>()

  remember(stop: BoundPendingStop): void {
    const key = canonicalSessionKey(stop.sessionId, stop.profile)

    this.pending.set(key, {
      sessionId: stop.sessionId,
      profile: canonicalProfile(stop.profile),
      ...(stop.wireProfile !== undefined ? { wireProfile: stop.wireProfile } : {}),
      executionGeneration: stop.executionGeneration,
      holdQueue: stop.holdQueue
    })
  }

  forget(sessionId: string, profile?: unknown): void {
    const key = canonicalSessionKey(sessionId, profile)

    this.pending.delete(key)
    this.inFlight.delete(key)
  }

  /**
   * Reconcile a newly attached snapshot against any buffered Stop for `(profile, sessionId)`.
   *
   * Returns the bound Stop to send ONLY when the reconnected snapshot proves the exact same
   * execution generation is still running (and no delivery is already in flight for it).
   * Any other snapshot (a different generation or a non-running session) discards the Stop so
   * it can never hit a later turn.
   */
  claimForSnapshot(
    sessionId: string,
    profile: unknown,
    snapshot: { execution_generation?: unknown; running?: unknown; info?: { execution_generation?: unknown; running?: unknown } }
  ): BoundPendingStop | null {
    const key = canonicalSessionKey(sessionId, profile)
    const entry = this.pending.get(key)

    if (!entry) {
      return null
    }

    const generation = snapshot.execution_generation ?? snapshot.info?.execution_generation
    const running = snapshot.running ?? snapshot.info?.running

    if (generation !== entry.executionGeneration || running !== true) {
      this.pending.delete(key)
      this.inFlight.delete(key)

      return null
    }

    if (this.inFlight.has(key)) {
      return null
    }

    this.inFlight.add(key)

    return entry
  }

  finishDelivery(stop: BoundPendingStop, acceptedOrTerminal: boolean): void {
    const key = canonicalSessionKey(stop.sessionId, stop.profile)

    this.inFlight.delete(key)

    if (acceptedOrTerminal && this.pending.get(key)?.executionGeneration === stop.executionGeneration) {
      this.pending.delete(key)
    }
  }

  has(sessionId: string, profile?: unknown): boolean {
    return this.pending.has(canonicalSessionKey(sessionId, profile))
  }

  clear(): void {
    this.pending.clear()
    this.inFlight.clear()
  }
}
