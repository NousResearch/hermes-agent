// Dial failures the secondary redial ladder (store/gateway.ts reconnectSecondary)
// treats as permanent for a scoped socket, and the stalled dials it budgets.

import { isGatewayReauthRequired, isRelayGatewayCloseCode, isStableOpen, reconnectBackoffDelayMs } from '@hermes/shared'

import { errorKind } from '@/lib/identity-trace'
import { isTimeoutError } from '@/lib/with-timeout'
import { noteCloudRowDialOutcome } from '@/store/cloud-dial-failure'
import { cloudMachineAsleep } from '@/store/cloud-machine-sleep'
import { gatewayState } from '@/store/gateway-registry-state'
import { isOpen, type Secondary } from '@/store/gateway-socket-entry'

export const errorText = (error: unknown): string => (error instanceof Error ? error.message : String(error ?? ''))

// Electron's getConnectionFor rejects with `No connection with id "…"` when
// the registry entry is gone. That is a permanent condition for the scoped
// socket, unlike transient transport errors.
export function isMissingConnectionError(error: unknown): boolean {
  return errorText(error).includes('No connection with id')
}

// Electron's spawn guard (assertLocalProfileCanStart) rejects with these when
// the profile's directory is gone or its DELETE is still in flight. For a
// renderer socket that condition is permanent: the backend it reconnects to
// can never come back, and every retry hammers the guard (#88769).
export function isMissingProfileError(error: unknown): boolean {
  const message = error instanceof Error ? error.message : String(error ?? '')

  return message.includes('no longer exists') || message.includes('is being deleted')
}

/** The close reason when a secondary's dial failed for good, else null. The registry no longer
 *  knows its connection (removed while it backed off), or Electron's deletion guard reports the
 *  profile itself gone or mid-delete: retrying can never succeed and hammers the spawn guard every
 *  backoff tick (#88769). */
export function permanentDialLoss(entry: Pick<Secondary, 'connectionId'>, error: unknown): null | string {
  const lost = (entry.connectionId && isMissingConnectionError(error)) || isMissingProfileError(error)

  return lost ? `connection or profile gone: ${errorKind(error)}` : null
}

// Consecutive STALLED automatic dials (a pool-slot wait or the 20s dial
// timeout, never a fast transport error) before a secondary parks. A
// tile-pinned scope stays wantOpen for the tile's lifetime, so an owner
// backend that keeps losing its slot wait otherwise re-queues a background
// spawn on every backoff tick forever — the queue/timeout treadmill in
// #103375. Fast failures (a gateway restarting, ECONNREFUSED) keep the
// ordinary unbounded backoff: they cost nothing and the socket must come back
// on its own. Parking keeps the entry; an explicit open of the scope
// (openGatewayForAgent foreground, ensureGatewayForAgent,
// ensureActiveGatewayOpen) re-arms it with a fresh budget, and the keeper
// retries it slowly (reviveDueStallPark).
export const SECONDARY_STALLED_DIAL_BUDGET = 3

// A stall-parked scope (remote powered off, VPN down) gets one fresh keeper attempt
// on this doubling, capped cadence so it reconnects by itself once the host
// answers. A permanently refused start never does: that needs the user's repair.
const STALL_PARK_RETRY_BASE_MS = 60_000
const STALL_PARK_RETRY_MAX_MS = 5 * 60_000

/** Park a scope whose stall budget ran out, scheduling its next keeper attempt. */
export function parkStalledSecondary(entry: Secondary): void {
  entry.stallParks += 1
  entry.stallRetryAt = Date.now() + Math.min(STALL_PARK_RETRY_MAX_MS, STALL_PARK_RETRY_BASE_MS * 2 ** (entry.stallParks - 1))
  entry.wantOpen = false
  entry.stalledDials = 0
}

/** A fresh stall budget with no slow retry pending: an explicit re-arm or a permanent park. */
export function resetDialBudget(entry: Secondary, wantOpen: boolean): void {
  entry.wantOpen = wantOpen
  entry.stalledDials = 0
  entry.stallRetryAt = null
}

/** An open socket: the next stall parking starts the slow retry from its shortest wait. */
export function forgetStallParks(entry: Secondary): void {
  entry.stalledDials = 0
  entry.stallParks = 0
  entry.stallRetryAt = null
}

/** Keeper tick: re-arm a stall-parked scope for ONE dial once its slow retry is due. */
export function reviveDueStallPark(entry: Secondary): void {
  if (entry.wantOpen || entry.stallRetryAt === null || Date.now() < entry.stallRetryAt) {
    return
  }

  entry.stallRetryAt = null
  entry.wantOpen = true
  entry.stalledDials = SECONDARY_STALLED_DIAL_BUDGET - 1
}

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

// Each SSH scope needs its own login, probe and attach. Leave room for interactive opens
// instead of asking the same host to start a whole roster in one tick.
const CONNECTION_BACKGROUND_DIAL_LIMIT = 4

// Retains and pre-warms share capacity with requests, but not their failure accounting.
export async function openWithDialLimit(
  entry: Secondary,
  wake: boolean,
  rearm: (entry: Secondary, priority: 'background') => void,
  open: (entry: Secondary, wake: boolean) => Promise<void>,
  activationLease = false
): Promise<void> {
  while (!wake && !activationLease) {
    const wait = waitForSiblingDial(entry)

    if (!wait) {
      break
    }

    await wait
    rearm(entry, 'background')

    if (isOpen(entry.gateway)) {
      return
    }
  }

  return open(entry, wake)
}

// Check synchronously: openSecondary sets connectPromise before the next waiter checks the limit.
export function waitForSiblingDial(entry: Secondary, signal?: AbortSignal): Promise<void> | null {
  // Joining this scope's dial doesn't start another one. Plain local profiles have no shared host.
  if (entry.connectPromise || !entry.connectionId || gatewayState().activeKey === entry.scope) {
    return null
  }

  const dials: Promise<void>[] = []

  for (const sibling of gatewayState().secondaries.values()) {
    if (sibling.connectionId === entry.connectionId && sibling.connectPromise) {
      dials.push(sibling.connectPromise)
    }
  }

  return dials.length >= CONNECTION_BACKGROUND_DIAL_LIMIT ? firstSettledDial(dials, signal) : null
}

// Keep this async even without a signal: the extra microtasks let the owner record a failed dial before waiters retry.
async function firstSettledDial(dials: Promise<void>[], signal?: AbortSignal): Promise<void> {
  signal?.throwIfAborted()
  const settled = Promise.race(dials).catch(() => undefined)

  if (!signal) {
    return settled
  }

  await new Promise<void>((resolve, reject) => {
    const abort = () => reject(signal.reason)
    signal.addEventListener('abort', abort, { once: true })
    void settled.then(() => {
      signal.removeEventListener('abort', abort)
      resolve()
    })
  })
}

// A capacity wait isn't a dial. Keep it separate from reconnecting so a scope that becomes
// active (or the user's Reconnect) can take over without the old waiter clearing the dial's latch.
const reconnectWaits = new WeakMap<Secondary, Promise<void>>()

export function deferConnectionReconnect(
  entry: Secondary,
  wake: boolean,
  scheduleReconnect: (entry: Secondary) => void,
  reconnect: (entry: Secondary) => Promise<void>
): boolean {
  const g = gatewayState()

  if (
    ((entry.gateway.signedOut || entry.reconnecting) && !wake) ||
    !entry.wantOpen ||
    g.secondaries.get(entry.scope) !== entry ||
    isOpen(entry.gateway) ||
    (g.activeKey !== entry.scope && cloudMachineAsleep(entry.connectionId))
  ) {
    return true
  }

  // A sibling profile scope of this connection just failed: its gateway is the one this dial would
  // reach (and mint a ws-ticket from). Wait out that window on this ladder's next rung.
  if (connectionDialCoolingDown(entry)) {
    reconnectWaits.delete(entry)
    scheduleReconnect(entry)

    return true
  }

  if (wake || g.activeKey === entry.scope) {
    reconnectWaits.delete(entry)

    return false
  }

  if (reconnectWaits.has(entry)) {
    return true
  }

  const wait = waitForSiblingDial(entry)

  if (!wait) {
    return false
  }

  reconnectWaits.set(entry, wait)
  void wait.then(() => {
    if (reconnectWaits.get(entry) === wait) {
      reconnectWaits.delete(entry)
      void reconnect(entry)
    }
  })

  return true
}

/** One dial of *entry* settled: its Cloud outcome (`noteCloudRowDialOutcome`) is recorded only while
 *  *entry* still owns its scope, so a replaced entry's late answer never undoes a repair. Returns
 *  whether a real failure now stands (the socket then parks until the user opens it again). */
export function noteSecondaryCloudOutcome(entry: Secondary, err: unknown): boolean {
  return gatewayState().secondaries.get(entry.scope) === entry && noteCloudRowDialOutcome(entry.connectionId, err)
}
