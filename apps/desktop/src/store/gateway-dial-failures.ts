// Dial failures the secondary redial ladder (store/gateway.ts reconnectSecondary)
// treats as permanent for a scoped socket, and the stalled dials it budgets.

import { isGatewayReauthRequired, isRelayGatewayCloseCode, isStableOpen, reconnectBackoffDelayMs } from '@hermes/shared'

import { isTimeoutError } from '@/lib/with-timeout'
import { noteCloudRowDialOutcome } from '@/store/cloud-dial-failure'
import { gatewayState } from '@/store/gateway-registry-state'
import type { Secondary } from '@/store/gateway-socket-entry'

// Electron's getConnectionFor rejects with `No connection with id "…"` when
// the registry entry is gone. That is a permanent condition for the scoped
// socket, unlike transient transport errors.
export function isMissingConnectionError(error: unknown): boolean {
  const message = error instanceof Error ? error.message : String(error ?? '')

  return message.includes('No connection with id')
}

// Electron's spawn guard (assertLocalProfileCanStart) rejects with these when
// the profile's directory is gone or its DELETE is still in flight. For a
// renderer socket that condition is permanent: the backend it reconnects to
// can never come back, and every retry hammers the guard (#88769).
export function isMissingProfileError(error: unknown): boolean {
  const message = error instanceof Error ? error.message : String(error ?? '')

  return message.includes('no longer exists') || message.includes('is being deleted')
}

// A synchronous stack overflow inside gateway.connect. Retrying it on the
// reconnect ladder opens the same socket again every few seconds and keeps
// the renderer overflowing. The entry stays; an explicit open can try once
// the route that dialed it has been repaired.
export function isCallStackOverflow(error: unknown): boolean {
  const message = error instanceof Error ? error.message : String(error ?? '')

  return error instanceof RangeError && message.includes('Maximum call stack size exceeded')
}

export function parkStackOverflow(entry: { wantOpen: boolean }, clearTimer: () => void, error: unknown): void {
  if (!isCallStackOverflow(error)) {
    return
  }

  entry.wantOpen = false
  clearTimer()
}

// Consecutive STALLED automatic dials (a pool-slot wait or the 20s dial
// timeout, never a fast transport error) before a secondary parks. A
// tile-pinned scope stays wantOpen for the tile's lifetime, so an owner
// backend that keeps losing its slot wait otherwise re-queues a background
// spawn on every backoff tick forever — the queue/timeout treadmill in
// #103375. Fast failures (a gateway restarting, ECONNREFUSED) keep the
// ordinary unbounded backoff: they cost nothing and the socket must come back
// on its own. Parking keeps the entry; any explicit open of the scope
// (requestGatewayForAgent, openGatewayForAgent, ensureGatewayForAgent,
// ensureActiveGatewayOpen) re-arms it with a fresh budget.
export const SECONDARY_STALLED_DIAL_BUDGET = 3

// A dial that waited out its budget (or a backend slot) rather than failing fast. The secondary
// ladder parks a scope after SECONDARY_STALLED_DIAL_BUDGET of these in a row (#103375).
export function isStalledDialError(error: unknown): boolean {
  if (isTimeoutError(error)) {
    return true
  }

  const message = error instanceof Error ? error.message : String(error ?? '')

  return message.includes('timed out while waiting for a free slot')
}

/** Update backoff/cooldown history when a secondary socket disconnects, logging relay closes (4513/4514). */
export function recordSecondaryDisconnect(entry: Secondary): void {
  const close = entry.gateway.lastSocketClose

  if (close && isRelayGatewayCloseCode(close.code)) {
    console.warn(
      `[gateway] scope="${entry.scope}" disconnected by relay (code=${close.code}${close.reason ? `, reason=${close.reason}` : ''})`
    )
  }

  // Same stable-open rule as the primary (#83134): an accept-then-close socket
  // is a failed attempt, so the ladder resets only after a socket that lived.
  if (isStableOpen(entry.openedAt)) {
    entry.reconnectAttempt = 0
    gatewayState().dialFailures.delete(entry.scope)
  } else if (entry.openedAt !== null) {
    recordDialFailure(entry)
  }

  entry.openedAt = null
}

export function recordDialFailure(
  entry: Pick<Secondary, 'connectionId' | 'scope'>,
  error?: unknown,
  ownerProbe = false
): void {
  // Auth rejection has its own ledger (reauthFailures) that already fails background callers fast.
  if (error !== undefined && isGatewayReauthRequired(error)) {
    return
  }

  const previous = gatewayState().dialFailures.get(entry.scope)

  gatewayState().dialFailures.set(entry.scope, {
    at: Date.now(),
    ownerProbe,
    streak: (previous?.streak ?? 0) + 1,
    connectionId: entry.connectionId ?? null
  })
}

/** True while a background caller must leave redialing to the ladder: the scope's last dial
 *  failed (or its socket died before RECONNECT_STABLE_OPEN_MS) inside a window that widens with
 *  the failure streak, on the same ceilings as the reconnect ladder. History clears on proof of
 *  health (a served RPC, or a socket that lived) and on a fresh start (foreground re-arm, connection
 *  removal, full teardown) — never on a bare open, so an accept-then-close backend keeps escalating. */
export function backgroundDialCoolingDown(scope: string, now = Date.now()): boolean {
  return coolingDown(gatewayState().dialFailures.get(scope), now)
}

function coolingDown(failure: undefined | { at: number; streak: number }, now: number): boolean {
  return failure !== undefined && now - failure.at < reconnectBackoffDelayMs(failure.streak - 1, { jitter: false })
}

/** True while ANOTHER scope of the same saved connection is cooling down. Every profile scope of a
 *  connection dials the same gateway, and each dial mints that gateway's one-use ws-ticket (an
 *  oauth row: a pass exchange too), so a gateway that keeps refusing or dropping sockets must back
 *  off per connection, not once per profile ladder running side by side. */
export function connectionDialCoolingDown(entry: Pick<Secondary, 'connectionId' | 'scope'>, now = Date.now()): boolean {
  if (!entry.connectionId) {
    return false
  }

  for (const [scope, failure] of gatewayState().dialFailures) {
    if (scope !== entry.scope && failure.connectionId === entry.connectionId && coolingDown(failure, now)) {
      return true
    }
  }

  return false
}

/** One dial of *entry* settled: its Cloud outcome (`noteCloudRowDialOutcome`) is recorded only while
 *  *entry* still owns its scope, so a replaced entry's late answer never undoes a repair. Returns
 *  whether a real failure now stands (the socket then parks until the user opens it again). */
export function noteSecondaryCloudOutcome(entry: Secondary, err: unknown): boolean {
  return gatewayState().secondaries.get(entry.scope) === entry && noteCloudRowDialOutcome(entry.connectionId, err)
}
