/**
 * A live session whose frames went missing on a socket that still looks healthy.
 *
 * Any inbound frame keeps the connection's heartbeat alive, so one busy session
 * can be stale while every other session streams. The shared client compares
 * what the owner numbered with what this window applied and fetches only that
 * session's missing window (`JsonRpcGatewayClient.catchUpSession`). This store
 * keeps what the chat shows while a known gap is being filled: when the session
 * last advanced ("last confirmed"), cleared once it is current again.
 *
 * A dropped frame with nothing after it leaves no hole to notice, so a live
 * turn that has been quiet for `LIVE_TURN_PROGRESS_PROBE_MS` asks the owner.
 * An answer with nothing newer is quiet computation and changes nothing on
 * screen; only missing frames are applied. A turn that stays quiet is asked
 * again with a doubling wait (capped at `LIVE_TURN_PROGRESS_PROBE_MAX_MS`),
 * because a final frame lost after the last answer leaves the same cursor.
 * Nothing is ever resubmitted.
 */

import type { GatewayEvent } from '@hermes/shared'
import { atom } from 'nanostores'

import type { HermesGateway } from '@/api/client'

import { gatewayState } from './gateway-registry-state'
import { isOpen } from './gateway-socket-entry'
import { $sessionStates, isLiveTurnAwaitingEvents } from './session-states'

export interface SessionCatchUp {
  /** When this session's applied cursor last advanced (ms since epoch), if known. */
  lastConfirmedAt?: number
}

/** Keyed by runtime session id. */
export const $sessionCatchUps = atom<ReadonlyMap<string, SessionCatchUp>>(new Map())

/** How long a live turn stays quiet before its owner is asked whether anything was missed. */
export const LIVE_TURN_PROGRESS_PROBE_MS = 12_000
/** The longest wait between two questions about one turn that stays quiet. */
export const LIVE_TURN_PROGRESS_PROBE_MAX_MS = 60_000
const PROBE_TICK_MS = 3_000

type CatchUpPayload = GatewayEvent<'session.catch_up'>['payload']

/** Mirror the shared client's `session.catch_up` for one runtime session. */
export function noteSessionCatchUp(runtimeId: string, payload: CatchUpPayload | undefined): void {
  const current = $sessionCatchUps.get()

  if (payload?.state === 'behind') {
    $sessionCatchUps.set(new Map(current).set(runtimeId, { lastConfirmedAt: payload.last_confirmed_at }))
  } else if (current.has(runtimeId)) {
    const next = new Map(current)

    next.delete(runtimeId)
    $sessionCatchUps.set(next)
  }
}

function gateways(): HermesGateway[] {
  const state = gatewayState()

  return [state.primaryGateway, ...[...state.secondaries.values()].map(entry => entry.gateway)].filter(
    (gateway): gateway is HermesGateway => Boolean(gateway && isOpen(gateway))
  )
}

interface QuietProbe {
  at: number
  seq: number
  /** How long this quiet stretch waits before its next question. */
  wait: number
}

// The cursor each quiet session was last asked about, and when to ask again.
const askedAt = new Map<string, QuietProbe>()

/** True when *runtimeId* was asked about this cursor recently enough; records a new question otherwise. */
function claimQuietProbe(runtimeId: string, seq: number, now: number): boolean {
  const asked = askedAt.get(runtimeId)

  if (asked?.seq === seq && now - asked.at < asked.wait) {
    return false
  }

  const wait = asked?.seq === seq ? Math.min(asked.wait * 2, LIVE_TURN_PROGRESS_PROBE_MAX_MS) : LIVE_TURN_PROGRESS_PROBE_MS

  askedAt.set(runtimeId, { at: now, seq, wait })

  return true
}
let ticker: ReturnType<typeof setInterval> | null = null

/** Ask the owner of each quiet live turn whether this window missed its frames. */
export function probeQuietLiveTurns(now = Date.now()): void {
  const states = $sessionStates.get()
  let live = 0

  for (const [runtimeId, state] of Object.entries(states)) {
    if (!isLiveTurnAwaitingEvents(state)) {
      askedAt.delete(runtimeId)

      continue
    }

    live += 1

    for (const gateway of gateways()) {
      // A dev-HMR survivor can predate the method.
      const progress = gateway.sessionProgress?.(runtimeId)

      if (!progress?.confirmedAt || now - progress.confirmedAt < LIVE_TURN_PROGRESS_PROBE_MS) {
        continue
      }

      if (!claimQuietProbe(runtimeId, progress.seq, now)) {
        break
      }

      void gateway.catchUpSession(runtimeId).then(outcome => {
        // No answer is not an answer: ask again on the next tick.
        if (outcome === 'failed' || outcome === 'skipped') {
          askedAt.delete(runtimeId)
        }
      })

      break
    }
  }

  if (live === 0 && ticker) {
    clearInterval(ticker)
    ticker = null
  }
}

$sessionStates.listen(states => {
  if (!ticker && Object.values(states).some(isLiveTurnAwaitingEvents)) {
    ticker = setInterval(() => probeQuietLiveTurns(), PROBE_TICK_MS)
  }
})
