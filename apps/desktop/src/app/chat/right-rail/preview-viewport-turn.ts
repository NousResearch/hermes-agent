/**
 * When the turn that set a preview viewport is over — judged by the turn's
 * identity (its `message.start` id), never by `busy` edges. A reconnect
 * clears `busy` on turns that may still be running
 * (`reconcileBusyStatesOnReconnect`) and keeps their turn id, so an idle flag
 * alone is not proof: an idle turn that was neither stopped nor replaced is
 * checked against the backend before its viewport is given back.
 *
 * Only a backend answer of `ended` gives the viewport back at once. A backend
 * that cannot answer yet (mid-reconnect) is asked again a few times first, and
 * an answer asked before the chat's state moved again (another reconnect, the
 * turn resuming) describes an older moment: it is asked again too.
 */

import { $sessionStates, checkLiveTurn } from '@/store/session-states'

export interface TurnState {
  busy: boolean
  interrupted?: boolean
  streamTurnId?: null | string
}

export type TurnStates = Readonly<Record<string, TurnState | undefined>>

/** What a viewport lease is bound to: the chat runtime and the turn it ran in. */
export interface TurnBound {
  runtimeId?: string
  turnId?: null | string
}

/** The turn `runtimeId` is in now (kept across a reconnect). */
export function currentTurnId(runtimeId: string | undefined, states: TurnStates = $sessionStates.get()): null | string {
  return (runtimeId && states[runtimeId]?.streamTurnId) || null
}

/** `over`: certainly ended (Stop, or the chat moved on to a newer turn).
 *  `idle`: not busy, but maybe only a reconnect's cleared flag.
 *  `live`: still running, or a runtime this window holds no state for
 *  (another window's session is not judged here). */
export function turnVerdict(bound: TurnBound, states: TurnStates): 'idle' | 'live' | 'over' {
  const state = bound.runtimeId ? states[bound.runtimeId] : undefined

  if (!state) {
    return 'live'
  }

  if ((state.streamTurnId ?? null) !== (bound.turnId ?? null)) {
    return 'over'
  }

  if (state.busy) {
    return 'live'
  }

  return state.interrupted ? 'over' : 'idle'
}

/** Waits before asking again when the backend gave no usable answer (about
 *  15 s in all); after the last one the viewport is given back. */
const RETRY_MS = [1_000, 2_000, 4_000, 8_000] as const

const confirming = new Set<TurnBound>()

/** Ask the backend whether `bound`'s idle turn still runs; `end` it only on
 *  a current `ended`, or once the retries run out. */
function confirmIdle<B extends TurnBound>(
  key: string,
  bound: B,
  end: (key: string, bound: B) => void,
  attempt: number
): void {
  const runtimeId = bound.runtimeId!
  const asked = $sessionStates.get()[runtimeId]
  confirming.add(bound)

  void checkLiveTurn(runtimeId).then(answer => {
    // Judge from the state now: `busy` may have come back meanwhile.
    const states = $sessionStates.get()
    const now = turnVerdict(bound, states)
    const current = states[runtimeId] === asked

    if (now === 'live' || (now === 'idle' && current && answer === 'running')) {
      // Still running: the next state change judges it again.
      confirming.delete(bound)

      return
    }

    if (now === 'over' || (current && answer === 'ended') || attempt >= RETRY_MS.length) {
      confirming.delete(bound)
      end(key, bound)

      return
    }

    setTimeout(() => confirmIdle(key, bound, end, attempt + 1), current ? RETRY_MS[attempt] : 0)
  })
}

/** Call `end` for each bound whose turn is over. An `idle` one ends only once
 *  the backend says its turn ended (`confirmIdle`); `end` must check that the
 *  bound is still the current one (a newer check may have replaced it). */
export function endFinishedTurns<B extends TurnBound>(
  bounds: Readonly<Record<string, B>>,
  states: TurnStates,
  end: (key: string, bound: B) => void
): void {
  for (const [key, bound] of Object.entries(bounds)) {
    const verdict = turnVerdict(bound, states)

    if (verdict === 'over') {
      end(key, bound)
    } else if (verdict === 'idle' && bound.runtimeId && !confirming.has(bound)) {
      confirmIdle(key, bound, end, 0)
    }
  }
}
