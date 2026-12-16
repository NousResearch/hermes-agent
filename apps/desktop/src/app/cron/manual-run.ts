import { atom } from 'nanostores'

/**
 * Which run a Run-now click produced. A gateway that names it answers the trigger with a top-level
 * `manual_execution_id`: the ledger attempt the click claimed, the same id its run-history row carries
 * as `cron_execution_id`. The click's pending state settles on that exact id, whatever state the row
 * is in by then (the trigger waits for the run, so it is usually already finished). Never on timing:
 * a scheduled run that started a moment before or after the click is not this click's run, and
 * neither is any row already in the history.
 *
 * Legacy fallback: a gateway that predates the field names no id, so the trigger's own answer is the
 * only evidence left and settles the click; no history row is labelled as this click's run.
 */
export function manualExecutionId(response: unknown): null | string {
  if (!response || typeof response !== 'object') {
    return null
  }

  const id = (response as { manual_execution_id?: unknown }).manual_execution_id

  return typeof id === 'string' && id.trim() ? id.trim() : null
}

/** A run is only ever this click's when it is on the same machine and agent as the click. */
export interface ManualRunScope {
  connectionId?: null | string
  profile?: null | string
}

export function manualRunKey(scope: ManualRunScope, jobId: string): string {
  return [scope.connectionId?.trim() ?? '', scope.profile?.trim() ?? '', jobId].join('\u0000')
}

export interface ManualRun {
  requestedAt: number
  /** undefined while the trigger is out; then the id the gateway named. */
  executionId?: string
}

/** Clicks still waiting on their run, per machine + agent + routine. Module-level so a surface that
 *  remounts (or reconnects) while the trigger is out still learns which run was its own. */
export const $manualRuns = atom<ReadonlyMap<string, ManualRun>>(new Map())

/** The run each finished click produced (its history row's label), for this app session. */
export const $manualRunIds = atom<ReadonlyMap<string, string>>(new Map())

function setRun(key: string, run: ManualRun | null) {
  const next = new Map($manualRuns.get())

  if (run) {
    next.set(key, run)
  } else {
    next.delete(key)
  }

  $manualRuns.set(next)
}

export function beginManualRun(key: string, requestedAt: number) {
  setRun(key, { requestedAt })
}

/** Record the trigger's answer for the click made at `requestedAt`; an answer naming no run is the
 *  legacy fallback and settles the click at once. */
export function answerManualRun(key: string, requestedAt: number, response: unknown) {
  if ($manualRuns.get().get(key)?.requestedAt !== requestedAt) {
    return
  }

  const executionId = manualExecutionId(response)

  if (!executionId) {
    setRun(key, null)

    return
  }

  setRun(key, { executionId, requestedAt })
  $manualRunIds.set(new Map($manualRunIds.get()).set(key, executionId))
}

/** Drop the click made at `requestedAt` (failed, timed out, or its run seen); a newer click survives. */
export function settleManualRun(key: string, requestedAt?: number) {
  const current = $manualRuns.get().get(key)

  if (current && (requestedAt === undefined || current.requestedAt === requestedAt)) {
    setRun(key, null)
  }
}

/** Whether `ids` (run-history `cron_execution_id`s, or the job's ledger attempts) include the click's
 *  own run. Only an exact id counts; a click still waiting on its answer is never settled here. */
export function manualRunSeen(run: ManualRun | undefined, ids: Iterable<null | string | undefined>): boolean {
  if (!run?.executionId) {
    return false
  }

  for (const id of ids) {
    if (id === run.executionId) {
      return true
    }
  }

  return false
}

/** Settle the click under `key` once one of `ids` is its run. */
export function settleManualRunIfSeen(key: string, ids: Iterable<null | string | undefined>) {
  const run = $manualRuns.get().get(key)

  if (run && manualRunSeen(run, ids)) {
    settleManualRun(key, run.requestedAt)
  }
}
