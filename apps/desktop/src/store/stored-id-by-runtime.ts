import { computed } from 'nanostores'

import { $sessionStates } from './session-states'

/** Runtime id → the stored conversation it is bound to (undefined while unpersisted). */
export type RuntimeBindings = Readonly<Record<string, string | undefined>>

let previousBindings: RuntimeBindings = {}

/** `$sessionStates` republishes on every streaming delta, but status/roster/todo
 *  projections read only runtime presence and each runtime's `storedSessionId`
 *  binding. Republish only when a runtime joins, leaves, or changes its stored
 *  binding so a streamed token never recomputes downstream stores. */
export const $storedIdByRuntime = computed($sessionStates, states => {
  const next: Record<string, string | undefined> = {}
  let unchanged = true
  let count = 0

  for (const [runtimeId, state] of Object.entries(states)) {
    const storedId = state?.storedSessionId ?? undefined
    next[runtimeId] = storedId
    count += 1
    unchanged &&= runtimeId in previousBindings && previousBindings[runtimeId] === storedId
  }

  unchanged &&= count === Object.keys(previousBindings).length

  return (previousBindings = unchanged ? previousBindings : next)
})
