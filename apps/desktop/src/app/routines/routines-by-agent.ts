import { useStore } from '@nanostores/react'

import { $apiRequestScope } from '@/api/client'
import type { CronJob } from '@/hermes'
import { agentSidebarKey } from '@/store/agent-sidebar-preferences'
import {
  $cronJobs,
  $cronJobsFailedError,
  $cronJobsFailedScope,
  $cronJobsSnapshotScope,
  isCronAuthError
} from '@/store/cron'
import { activeGatewayConnectionId } from '@/store/gateway'

import { compareRoutines } from './routine-model'

export interface AgentRoutinesState {
  authFailed: boolean
  error: unknown
  failed: boolean
  jobs: CronJob[]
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

/** One agent's routines plus load-failure state for its scope, so a 401 or fetch failure never reads as empty. */
export function useAgentRoutinesState(owner: { connectionId?: null | string; profile?: string }): AgentRoutinesState {
  const jobs = useStore($cronJobs)
  const snapshotScope = useStore($cronJobsSnapshotScope)
  const failedScope = useStore($cronJobsFailedScope)
  const failedError = useStore($cronJobsFailedError)
  const requestScope = useStore($apiRequestScope)

  if (!owner.profile) {
    return { authFailed: false, error: null, failed: false, jobs: [] }
  }

  // An owner on the ambient source is on the connection the snapshot was read from.
  const connectionId = owner.connectionId ?? (snapshotScope.split('\u0000')[0] || null)
  const agentJobs = routinesByAgent(jobs, snapshotScope).get(agentSidebarKey({ connectionId, profile: owner.profile })) ?? []
  const failed = agentJobs.length === 0 && cronScopeMatchesOwner(failedScope, owner, requestScope.connectionId)
  const authFailed = failed && isCronAuthError(failedError)

  return { authFailed, error: failed ? failedError : null, failed, jobs: agentJobs }
}

/** One agent's routines; none while its owner is unknown. */
export function useAgentRoutines(owner: { connectionId?: null | string; profile?: string }): CronJob[] {
  return useAgentRoutinesState(owner).jobs
}
