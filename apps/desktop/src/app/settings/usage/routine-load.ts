import { getCronUsage } from '@/hermes'
import type { CronJobUsage } from '@/types/cron'

import type { AgentUsageScope } from './load'

/** One agent the card reads, with the name the page shows for it. */
export interface LabeledUsageScope extends AgentUsageScope {
  label: string
}

/** A routine's figures with the agent (and machine) that owns it: the pause and the link act there. */
export interface ScopedRoutineUsage extends CronJobUsage {
  agentLabel: string
  scope: AgentUsageScope
}

interface RoutineUsageResult {
  rows: ScopedRoutineUsage[]
  /** Every agent's backend refused the read (a Hermes from before the route). */
  unavailable: boolean
}

/** Each agent's routines for the period, read from its own profile and kept apart by (agent, id):
 *  two agents' same-named routines are two rows. One agent failing keeps the others' rows. */
export async function loadRoutineUsage(period: number, scopes: readonly LabeledUsageScope[]): Promise<RoutineUsageResult> {
  const settled = await Promise.allSettled(
    scopes.map(async scope => {
      const rows = await getCronUsage(period, { connectionId: scope.connectionId, profile: scope.profile })

      return rows.map(row => ({ ...row, agentLabel: scope.label, scope: { connectionId: scope.connectionId, profile: scope.profile } }))
    })
  )

  const rows = settled.flatMap(outcome => (outcome.status === 'fulfilled' ? outcome.value : []))

  return { rows, unavailable: scopes.length > 0 && settled.every(outcome => outcome.status === 'rejected') }
}
