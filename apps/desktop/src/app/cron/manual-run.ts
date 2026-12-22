import { atom } from 'nanostores'

/**
 * Which run a Run-now click produced. A gateway that names it answers the trigger with a top-level
 * `manual_execution_id`: the ledger attempt the click claimed, the same id its run-history row carries
 * as `cron_execution_id`. That id labels the click's own row; never timing (a scheduled run that
 * started a moment before or after the click is not this click's run).
 *
 * The click's pending (busy) state covers only the trigger request. The trigger waits for the run, so
 * by its answer the run is finished or the job's ledger shows it live (`live_execution`), which keeps
 * the routine busy on its own. Waiting for its history row instead left the click busy for good
 * whenever that row was never read (history not open, or the run already behind the ledger's newest).
 *
 * Legacy fallback: a gateway that predates the field names no id; no history row is labelled.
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
}

/** Clicks whose trigger is still out, per machine + agent + routine. Module-level so a surface that
 *  remounts (or reconnects) while the trigger is out still shows the click as pending. */
export const $manualRuns = atom<ReadonlyMap<string, ManualRun>>(new Map())

/** Last click per routine in this window. null means the gateway supplied no run ID. */
export const $manualRunIds = atom<ReadonlyMap<string, null | string>>(new Map())

export function beginManualRun(key: string, requestedAt: number) {
  $manualRuns.set(new Map($manualRuns.get()).set(key, { requestedAt }))
}

/** Record which run the trigger's answer for the click made at `requestedAt` named (null when an older
 *  gateway named none). The click itself settles when its request ends (`settleManualRun`). */
export function answerManualRun(key: string, requestedAt: number, response: unknown) {
  if ($manualRuns.get().get(key)?.requestedAt !== requestedAt) {
    return
  }

  $manualRunIds.set(new Map($manualRunIds.get()).set(key, manualExecutionId(response)))
}

/** Drop the click made at `requestedAt` once its request ended (answered, failed or timed out); a
 *  newer click on the same routine survives. */
export function settleManualRun(key: string, requestedAt: number) {
  if ($manualRuns.get().get(key)?.requestedAt !== requestedAt) {
    return
  }

  const next = new Map($manualRuns.get())

  next.delete(key)
  $manualRuns.set(next)
}
