import type { ClientSessionState } from '@/app/types'
import { stableRecord } from '@/lib/stable-array'

import { sessionNeedsInput } from './session-card-wait'

/** The part of a runtime's state that status views read. */
export interface RuntimeStatus {
  busy: boolean
  /** No message in it yet, or its transcript was released. */
  empty: boolean
  needsInput: boolean
  storedSessionId: null | string | undefined
}

// Null prototype, here and in every rebuild: a runtime id can be any string, `__proto__` included.
let previous: Readonly<Record<string, RuntimeStatus>> = Object.create(null)

/** Project `$sessionStates` onto {@link RuntimeStatus}. The states republish on every streamed
 *  token; the projection keeps its reference until a runtime joins, leaves or changes status. */
export function projectRuntimeStatus(
  states: Readonly<Record<string, ClientSessionState | undefined>>
): Readonly<Record<string, RuntimeStatus>> {
  const next: Record<string, RuntimeStatus> = Object.create(null)

  for (const [runtimeId, state] of Object.entries(states)) {
    const held = previous[runtimeId]
    const busy = Boolean(state?.busy)
    const empty = !state?.messages?.length
    const needsInput = sessionNeedsInput(state, runtimeId)
    const storedSessionId = state?.storedSessionId

    next[runtimeId] =
      held?.busy === busy &&
      held.empty === empty &&
      held.needsInput === needsInput &&
      held.storedSessionId === storedSessionId
        ? held
        : { busy, empty, needsInput, storedSessionId }
  }

  return (previous = stableRecord(previous, next))
}
