import { getUsageAnalytics } from '@/hermes'
import type { AnalyticsResponse } from '@/types/hermes'

import { mergeUsageAnalytics } from './aggregate'

export interface AgentUsageScope {
  connectionId: null | string
  profile: string
}

export interface AgentUsageResult {
  /** A partial failure's message; the aggregate still renders when any agent answered. */
  error: string
  usage: AnalyticsResponse
}

const message = (error: unknown) => (error instanceof Error ? error.message : String(error))

/** One period's usage for the connected machine: a single agent asks its own profile directly,
 *  several ask in parallel and fold together, and a partial failure keeps every answer it got. */
export async function loadUsageAnalytics(
  period: number,
  scopes: readonly AgentUsageScope[]
): Promise<AgentUsageResult> {
  if (scopes.length === 0) {
    return { error: '', usage: await getUsageAnalytics(period) }
  }

  if (scopes.length === 1) {
    return { error: '', usage: await getUsageAnalytics(period, scopes[0]) }
  }

  const settled = await Promise.allSettled(scopes.map(scope => getUsageAnalytics(period, scope)))
  const answered = settled.flatMap(outcome => (outcome.status === 'fulfilled' ? [outcome.value] : []))
  const rejected = settled.find(outcome => outcome.status === 'rejected')

  if (answered.length === 0) {
    throw rejected?.status === 'rejected' ? rejected.reason : new Error('Usage is unavailable.')
  }

  return {
    error: rejected?.status === 'rejected' ? message(rejected.reason) : '',
    usage: mergeUsageAnalytics(answered, period)
  }
}
