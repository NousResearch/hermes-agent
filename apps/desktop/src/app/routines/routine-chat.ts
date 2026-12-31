import type { CronJob } from '@/hermes'
import { type AskOwner, draftForHermes } from '@/store/ask-hermes'
import { $fleetRoster, agentBackendProfile } from '@/store/fleet-roster'

import { normalizeRoutineConnectionId } from './routines-store'

/** The agent a routine belongs to, as a chat with it is opened: on the routine's own machine, under the name
 *  this app has for it. A machine lists its agents its own way, which a pinned SSH connection renames here. */
export function routineOwner(routine: Pick<CronJob, 'connection_id' | 'profile'>): AskOwner {
  const connectionId = normalizeRoutineConnectionId(routine.connection_id)
  const targetProfile = routine.profile || 'default'

  const agent = $fleetRoster
    .get()
    ?.agents.find(row => row.connectionId === connectionId && agentBackendProfile(row) === targetProfile)

  return agent && agent.profile !== targetProfile
    ? { connectionId, profile: agent.profile, targetProfile }
    : { connectionId, profile: targetProfile }
}

/** Open a new chat with the agent `routine` belongs to, `text` in its message box, unsent. */
export function openRoutineChat(routine: Pick<CronJob, 'connection_id' | 'profile'>, text: string): void {
  draftForHermes(text, routineOwner(routine))
}
