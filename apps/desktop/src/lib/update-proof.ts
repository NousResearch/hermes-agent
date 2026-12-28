import type { ActionStatusResponse } from '@/types/hermes'

/** The completion marker of THIS action, which outlives the dashboard restarting itself. */
export function completedAfterRestart(
  status: ActionStatusResponse,
  actionId: string | undefined
): boolean {
  return !!actionId && status.lines.some(line => line === `=== hermes-update completed ${actionId} ===`)
}

/** Whether the durable update receipt attached to the status proves the
 *  outcome of THIS apply (#91277 bullet 3). Only a finished receipt whose
 *  run started at-or-after we kicked the update off counts — an older
 *  receipt describes a previous update, and a still-running one proves
 *  nothing yet. The 60s slack absorbs client/backend clock skew. */
export function receiptProvesOutcome(
  status: ActionStatusResponse,
  applyStartedAtMs: number,
  actionId: string | undefined
): boolean {
  const receipt = status.receipt

  if (!receipt || !receipt.finished_at || !receipt.started_at) {
    return false
  }

  if (receipt.outcome !== 'success' && receipt.outcome !== 'partial' && receipt.outcome !== 'failed') {
    return false
  }

  // A backend that records the writing action (null for a CLI run) proves
  // identity directly: another action's success cannot certify this one.
  if (actionId && receipt.action_id !== undefined) {
    return receipt.action_id === actionId
  }

  const startedMs = Date.parse(receipt.started_at)

  return Number.isFinite(startedMs) && startedMs >= applyStartedAtMs - 60_000
}
