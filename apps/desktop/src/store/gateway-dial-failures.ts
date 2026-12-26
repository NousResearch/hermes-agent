// Dial failures the secondary redial ladder (store/gateway.ts reconnectSecondary)
// treats as permanent for a scoped socket, and the stalled dials it budgets.

import { isGatewayReauthRequired, isRelayGatewayCloseCode, isStableOpen, reconnectBackoffDelayMs } from '@hermes/shared'

import { errorKind } from '@/lib/identity-trace'
import { isTimeoutError } from '@/lib/with-timeout'
import { noteCloudRowDialOutcome } from '@/store/cloud-dial-failure'
import { isKeptRoute } from '@/store/gateway-kept-routes'
import { gatewayState } from '@/store/gateway-registry-state'
import type { Secondary } from '@/store/gateway-socket-entry'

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
// #103375. Parking keeps the entry; an explicit open of the scope
// (openGatewayForAgent foreground, ensureGatewayForAgent,
// ensureActiveGatewayOpen) re-arms it with a fresh budget, and the keeper
// retries it slowly (reviveDueStallPark).
export const SECONDARY_STALLED_DIAL_BUDGET = 3

// Consecutive FAST failures of a kept route's automatic redials before it parks, through the same slow
// keeper retry as a stall park. A kept route is redialed for the window's lifetime, so a refusal that
// never clears (a login that may not run Hermes, a missing path, a backend that accepts and closes)
// otherwise costs a full remote bring-up every backoff tick forever. A gateway that is merely
// restarting is retried more slowly after the budget (the first revive is 60 to 90 s later). Five matches the
// primary boot loop's cap (BOOT_RETRY_MAX_ATTEMPTS in use-gateway-boot.ts).
// What counts: a refused automatic dial of a kept route, and a socket that opened and died inside the
// stable-open window (RECONNECT_STABLE_OPEN_MS, the rule the ladder already uses). What does not: the
// user's own Reconnect, a dial of a route nobody keeps, a refusal that already parked the scope.
// What resets it: a socket that lived past the stable-open window, and a person's open or Reconnect. A
// person's clicked Stop or prompt revives a parked scope for ONE counted dial and refills nothing.
export const SECONDARY_FAST_DIAL_BUDGET = 5

// A person's own control request (a clicked Stop, a prompt) that meets a parked scope may
// revive it for ONE dial, but at most once per this many milliseconds per scope. A failed revived dial
// is counted and parks the scope again, so a request loop costs one dial per interval, not one per
// request. 30 s is a judgement for John to confirm, not a measured value.
export const PERSON_REVIVE_MIN_INTERVAL_MS = 30_000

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
  entry.fastDials = 0
  entry.revivedFromPark = false
}

export function clearStallReviveTimer(entry: Secondary): void {
  if (entry.stallReviveTimer) {
    clearTimeout(entry.stallReviveTimer)
    entry.stallReviveTimer = null
  }
}

/**
 * One FAST failure of a kept route: a refused automatic dial, or a socket that died inside the
 * stable-open window. Counts only while the scope still wants to be open, so a refusal that already
 * parked it for the user (unserved profile, sign-in) is never turned into a timed retry. A scope that
 * was revived from a park counts too, kept or not (revivedFromPark), so the one dial a revival allows
 * parks it again after the keeper has let the route go. A scope that was never parked is counted only
 * while its route is kept. Parks the scope at the budget; returns true when it did.
 */
export function noteFastDialFailure(entry: Secondary): boolean {
  if (!entry.wantOpen || !(entry.revivedFromPark || isKeptRoute(entry.connectionId, entry.profile))) {
    return false
  }

  entry.fastDials += 1

  if (entry.fastDials < SECONDARY_FAST_DIAL_BUDGET) {
    return false
  }

  console.warn(
    `[gateway] parking scope="${entry.scope}" after ${entry.fastDials} fast dial failures; the keeper retries it slowly`
  )
  parkStalledSecondary(entry)
  entry.fastParked = true

  return true
}

/** A fresh stall budget with no slow retry pending: an explicit re-arm or a permanent park. */
export function resetDialBudget(entry: Secondary, wantOpen: boolean): void {
  entry.wantOpen = wantOpen
  entry.stalledDials = 0
  entry.fastDials = 0
  entry.fastParked = false
  entry.stallRetryAt = null
  entry.revivedFromPark = false
  clearStallReviveTimer(entry)
}

/** A socket opened: the stall budget starts again. The fast-failure count and the park pace are NOT
 *  forgotten here, because a socket that opens and dies at once is a failed attempt; they restart
 *  only once a socket has lived past the stable-open window (recordSecondaryDisconnect). */
export function forgetStallParks(entry: Secondary): void {
  entry.stalledDials = 0
  entry.fastParked = false
  entry.stallRetryAt = null
  clearStallReviveTimer(entry)

  if (entry.fastDials === 0) {
    entry.stallParks = 0
  }
}

/** Re-arm a budget-parked scope for ONE dial; the next failure parks it again, with a longer wait. */
function reviveStallParkOnce(entry: Secondary): void {
  entry.stallRetryAt = null
  entry.fastParked = false
  entry.wantOpen = true
  entry.stalledDials = SECONDARY_STALLED_DIAL_BUDGET - 1
  entry.fastDials = SECONDARY_FAST_DIAL_BUDGET - 1
  entry.revivedFromPark = true
  clearStallReviveTimer(entry)
}

/** Keeper tick: re-arm a stall-parked scope for ONE dial once its slow retry is due. */
export function reviveDueStallPark(entry: Secondary): void {
  if (entry.wantOpen || entry.stallRetryAt === null || Date.now() < entry.stallRetryAt) {
    return
  }

  reviveStallParkOnce(entry)
}

/**
 * Revive a parked scope for ONE dial now, ahead of its slow retry. Used by the lease timer when the
 * retry falls due. Not a refill of the budget. A scope parked for a refusal (stallRetryAt null) is
 * never revived here.
 */
export function reviveStallParkNow(entry: Secondary): boolean {
  if (entry.wantOpen || entry.stallRetryAt === null) {
    return false
  }

  reviveStallParkOnce(entry)

  return true
}

/** What a person's revival changed, so a revival that never reached a dial can be taken back exactly. */
export interface PersonRevival {
  reconnectAttempt: number
  stallParks: number
  stallRetryAt: number
  fastParked: boolean
}

/**
 * A person's clicked Stop, or a prompt's lease retain, met a parked scope: revive it for ONE dial, at
 * most once per PERSON_REVIVE_MIN_INTERVAL_MS. Returns what it changed, or null when it did not revive
 * (the scope is open, parked for a refusal, or a dial STARTED less than the interval ago). The interval
 * is consumed by notePersonDialStarted, not here: a revival whose request never reaches a dial (a
 * cooldown, a sleeping Cloud machine) is taken back with restoreUnattemptedRevival and spends nothing.
 * The revived dial is counted by the caller, so it parks the scope again if it fails. Not a refill of
 * the budget.
 */
export function revivePersonRequest(entry: Secondary): null | PersonRevival {
  if (entry.wantOpen || entry.stallRetryAt === null) {
    return null
  }

  if (entry.personReviveAt !== null && Date.now() - entry.personReviveAt < PERSON_REVIVE_MIN_INTERVAL_MS) {
    return null
  }

  const revival: PersonRevival = {
    fastParked: entry.fastParked,
    reconnectAttempt: entry.reconnectAttempt,
    stallParks: entry.stallParks,
    stallRetryAt: entry.stallRetryAt
  }

  reviveStallParkOnce(entry)

  return revival
}

/** The revived dial really started: only now is the person-revival interval spent. */
export function notePersonDialStarted(entry: Secondary): void {
  entry.personReviveAt = Date.now()
}

/** Take back a person's revival whose request never reached a dial: the scope is parked exactly as before. */
export function restoreUnattemptedRevival(entry: Secondary, revival: PersonRevival): void {
  entry.wantOpen = false
  entry.revivedFromPark = false
  entry.stalledDials = 0
  entry.fastDials = 0
  entry.fastParked = revival.fastParked
  entry.stallParks = revival.stallParks
  entry.stallRetryAt = revival.stallRetryAt
  entry.reconnectAttempt = revival.reconnectAttempt
}

/**
 * Arm the timer that revives a parked scope (a fast-failure park or a stall park) a running turn still
 * holds. The keeper revives a route it keeps; once it lets go (the primary now serves the connection,
 * or it left the registry), nothing else would, and the turn's events and replies would wait for a
 * person to act. One shot: the callback decides whether to revive, and nothing re-arms it but a new park.
 */
export function armStallReviveTimer(entry: Secondary, revive: () => void): void {
  clearStallReviveTimer(entry)

  if (entry.wantOpen || entry.stallRetryAt === null) {
    return
  }

  entry.stallReviveTimer = setTimeout(
    () => {
      entry.stallReviveTimer = null
      revive()
    },
    Math.max(0, entry.stallRetryAt - Date.now())
  )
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
    entry.fastDials = 0
    entry.stallParks = 0
    entry.revivedFromPark = false
    gatewayState().dialFailures.delete(entry.scope)
  } else if (entry.openedAt !== null) {
    recordDialFailure(entry)
    // The fast-failure budget treats it as the failed attempt it is (see SECONDARY_FAST_DIAL_BUDGET).
    noteFastDialFailure(entry)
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
