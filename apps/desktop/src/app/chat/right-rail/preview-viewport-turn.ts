/**
 * When the turn that set a preview viewport is over — judged by the turn's
 * identity (its `message.start` id), never by `busy` edges. A reconnect
 * clears `busy` on turns that may still be running
 * (`reconcileBusyStatesOnReconnect`) and keeps their turn id, so an idle flag
 * alone is not proof: an idle turn that was neither stopped nor replaced is
 * checked against the backend before its viewport is given back.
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

const confirming = new Set<TurnBound>()

/** Call `end` for each bound whose turn is over. An `idle` one ends only once
 *  the backend does not report its turn running; `end` must check that the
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
      confirming.add(bound)
      void checkLiveTurn(bound.runtimeId).then(answer => {
        confirming.delete(bound)
        // Judge from the state now: `busy` may have come back meanwhile.
        const now = turnVerdict(bound, $sessionStates.get())

        if (now === 'over' || (now === 'idle' && answer !== 'running')) {
          end(key, bound)
        }
      })
    }
  }
}
