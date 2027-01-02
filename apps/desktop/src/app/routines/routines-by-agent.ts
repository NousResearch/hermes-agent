import { useStore } from '@nanostores/react'
import { useEffect } from 'react'

import { $apiRequestScope } from '@/api/client'
import type { CronJob } from '@/hermes'
import { isAuthRejection } from '@/lib/auth-rejection'
import { agentSidebarKey } from '@/store/agent-sidebar-preferences'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import {
  $cronJobsLoadFailure,
  $cronJobsSnapshotScope
} from '@/store/cron'
import { $dismissedRoutineRuns } from '@/store/dismissed-routine-runs'
import { agentBackendProfile } from '@/store/fleet-roster'
import { activeGatewayConnectionId } from '@/store/gateway'
import { machineOrderKey } from '@/store/portal-agent-order'

import { $routineJobs, markDismissedFailures } from './routine-dismissal'
import { $machineRoutines, $windowMachine, machineEndpoint, pollMachineRoutines } from './routine-machines'
import { compareRoutines } from './routine-model'

export interface AgentRoutinesState {
  authFailed: boolean
  error: unknown
  failed: boolean
  jobs: CronJob[]
  /** Another machine that has not answered yet: its agent may have routines. */
  loading?: boolean
}

/** Whether a cron list request scope (`<connection>\0<profile|all>`) covers this agent owner. */
export function cronScopeMatchesOwner(
  scope: string,
  owner: { connectionId?: null | string; profile?: string },
  ambientConnection: null | string = null
): boolean {
  if (!scope || !owner.profile) {
    return false
  }

  const [scopeConnection, listed] = scope.split('\u0000')

  if (listed !== 'all' && listed !== owner.profile) {
    return false
  }

  const activeConnection = activeGatewayConnectionId()
  const scopeConn = scopeConnection || activeConnection
  const ownerConn = owner.connectionId?.trim() || ambientConnection || activeConnection

  return (scopeConn || null) === (ownerConn || null)
}

/** Each agent's routines from the shared snapshot, keyed like the chat sidebar's agents and in the
 *  Routines page's order. A snapshot with no owning scope (wiped by a switch) says nothing about
 *  anyone's routines. */
export function routinesByAgent(jobs: readonly CronJob[], scope: string): Map<string, CronJob[]> {
  const byAgent = new Map<string, CronJob[]>()

  if (!scope) {
    return byAgent
  }

  const [connection, listed] = scope.split('\u0000')

  for (const job of [...jobs].sort(compareRoutines)) {
    const profile = listed === 'all' ? job.profile : listed

    if (!profile) {
      continue
    }

    const key = agentSidebarKey({ connectionId: connection || null, profile })
    byAgent.set(key, [...(byAgent.get(key) ?? []), job])
  }

  return byAgent
}

/** The same for an agent of a machine this window is not on; null for one of the window's own. */
function useOtherMachineAgent(owner: { connectionId?: null | string; profile?: string }): AgentRoutinesState | null {
  const own = useStore($windowMachine)
  const lists = useStore($machineRoutines)
  const dismissed = useStore($dismissedRoutineRuns)
  const connectionId = owner.connectionId?.trim() ?? ''
  const elsewhere = Boolean(connectionId && own) && machineOrderKey(connectionId) !== machineOrderKey(own)
  const endpoint = useStore($connectionsRegistry) && machineEndpoint(connectionId)

  useEffect(() => {
    if (elsewhere) {
      void pollMachineRoutines(connectionId)
    }
  }, [connectionId, elsewhere, endpoint])

  if (!elsewhere) {
    return null
  }

  // A saved connection pointed at another address: the old machine's list is not this one's.
  const list = lists[connectionId]?.endpoint === endpoint ? lists[connectionId] : undefined
  // The machine's list names its agents its own way, which a pinned SSH connection renames here.
  const profile = agentBackendProfile({ connectionId, profile: owner.profile ?? '' }) ?? owner.profile
  const marked = markDismissedFailures(list?.jobs ?? [], dismissed, { connectionId, profile: null })
  const jobs = marked.filter(job => job.profile === profile).sort(compareRoutines)
  const failed = jobs.length === 0 && Boolean(list?.failure || (profile && list?.unread.includes(profile)))

  return { authFailed: false, error: null, failed, jobs, loading: !list }
}

/** One agent's routines plus load-failure state for its scope, so a 401 or fetch failure never reads as empty. */
export function useAgentRoutinesState(owner: { connectionId?: null | string; profile?: string }): AgentRoutinesState {
  const jobs = useStore($routineJobs)
  const snapshotScope = useStore($cronJobsSnapshotScope)
  const failure = useStore($cronJobsLoadFailure)
  const requestScope = useStore($apiRequestScope)

  const elsewhere = useOtherMachineAgent(owner)

  if (!owner.profile) {
    return { authFailed: false, error: null, failed: false, jobs: [] }
  }

  if (elsewhere) {
    return elsewhere
  }

  // An owner on the ambient source is on the connection the snapshot was read from.
  const connectionId = owner.connectionId ?? (snapshotScope.split('\u0000')[0] || null)
  const agentJobs = routinesByAgent(jobs, snapshotScope).get(agentSidebarKey({ connectionId, profile: owner.profile })) ?? []
  const failed = agentJobs.length === 0 && cronScopeMatchesOwner(failure?.scope ?? '', owner, requestScope.connectionId)
  const authFailed = failed && isAuthRejection(failure?.error)

  return { authFailed, error: failed ? failure?.error : null, failed, jobs: agentJobs }
}

/** One agent's routines; none while its owner is unknown. */
export function useAgentRoutines(owner: { connectionId?: null | string; profile?: string }): CronJob[] {
  return useAgentRoutinesState(owner).jobs
}
