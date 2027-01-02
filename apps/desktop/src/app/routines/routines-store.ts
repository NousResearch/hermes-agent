import { atom } from 'nanostores'

import { getApiRequestConnection } from '@/api/client'
import type { CronJob } from '@/hermes'
import { activeGatewayConnectionId } from '@/store/gateway'
import { machineOrderKey } from '@/store/portal-agent-order'

/** The machine a routine lives on: `null`/empty means this window's own, which the ambient route names
 *  (the primary when it is in front, a foregrounded secondary otherwise). The hold and the list resolve
 *  it the same way, so a routine held on this machine is hidden here, never on another one. */
export function normalizeRoutineConnectionId(connectionId: null | string | undefined): null | string {
  return connectionId?.trim() || getApiRequestConnection() || activeGatewayConnectionId()
}

/** A routine is (machine, agent, id): two agents can each own a `daily-brief`, and so can two agents
 *  of the same name on two machines. */
export interface RoutineRef {
  connectionId: null | string
  id: string
  profile: string
}

type RoutineIdentity = Pick<CronJob, 'connection_id' | 'id' | 'profile'>

const machineOf = (connectionId: null | string | undefined) =>
  machineOrderKey(normalizeRoutineConnectionId(connectionId))

export const routineKey = (job: RoutineIdentity) =>
  `${machineOf(job.connection_id)}\u0000${job.profile ?? ''}\u0000${job.id}`

export const sameRoutine = (job: RoutineIdentity, ref: null | RoutineRef) =>
  Boolean(ref) &&
  job.id === ref?.id &&
  (job.profile ?? '') === ref.profile &&
  machineOf(job.connection_id) === machineOf(ref.connectionId)

/** The machine is resolved now: a ref made on this window's machine never follows the window to another. */
export const refOf = (job: RoutineIdentity): RoutineRef => ({
  connectionId: normalizeRoutineConnectionId(job.connection_id),
  id: job.id,
  profile: job.profile ?? ''
})

/** The routine the page's stage shows; null shows the Routines list. In memory only, so every window
 *  keeps its own. Leaving Routines or picking it in the rail clears it: coming back to Routines shows
 *  the list, as classic did, while a link to one routine sets it on the way in. */
export const $routineSelection = atom<null | RoutineRef>(null)

export function selectRoutine(ref: null | RoutineRef): void {
  $routineSelection.set(ref)
}

/** The create / edit sheet: the Routines page is the only place a routine is created or changed.
 *  `profile` preselects the agent of a new routine (an agent's page sends its own). */
export type RoutineSheet =
  | { mode: 'closed' }
  | { mode: 'create'; profile: null | string }
  | { mode: 'edit'; ref: RoutineRef }

export const $routineSheet = atom<RoutineSheet>({ mode: 'closed' })

export function openRoutineSheet(sheet: RoutineSheet): void {
  $routineSheet.set(sheet)
}

export function closeRoutineSheet(): void {
  $routineSheet.set({ mode: 'closed' })
}
