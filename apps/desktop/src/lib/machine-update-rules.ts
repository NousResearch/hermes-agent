/**
 * What another machine's update is doing, judged from what that machine answers. Pure: the store
 * polls (`store/machine-update-progress.ts`), this decides. "Done" and "failed" are only said on
 * proof; losing contact, or running out of patience, is `unknown` and never a failure.
 */

import type { UpdateReceiptDetail } from '@/api/system'
import { completedAfterRestart } from '@/lib/update-proof'
import type { ActionStatusResponse, UpdateReceiptSummary } from '@/types/hermes'

export type MachineUpdatePhase =
  | 'cancelled'
  | 'done'
  | 'failed'
  | 'sign-in'
  | 'starting'
  | 'unknown'
  | 'updating'
  | 'waiting'

export type MachineUpdateStep = 1 | 2 | 3 | 4 | 5

/** `recheck` is the one reason a live run carries: the user asked to look at it again. */
export type MachineUpdateReason = 'exit' | 'not-sent' | 'recheck' | 'refused' | 'superseded' | 'timeout'

/** One machine's update, as saved: no address, credential, log line or machine-written text. */
export interface MachineUpdateRun {
  /** The machine answered the request to start: until then there is nothing to follow. */
  accepted: boolean
  /** The machine's own id for this run; null on a Hermes that names none. */
  actionId: string | null
  /** `started_at` of another run's receipt this row follows, when that run held the machine first. */
  borrowedReceipt: string | null
  connectionId: string
  /** Watched time, without waiting for work to finish or this computer's sleep. */
  observedMs: number
  /** Watched time with an update still open but no process behind it. */
  orphanMs: number
  /** The update is in, and one step after it is left to the user. */
  owed: boolean
  phase: MachineUpdatePhase
  reason: MachineUpdateReason | null
  /** Made here; a new run always replaces the old one. */
  runId: string
  /** Watched time since the machine last answered. */
  silentMs: number
  startedAt: number
  step: MachineUpdateStep | null
  /** Where the row led when the update started (hashed). */
  targetHash: string
  waitingCount: number
}

export type MachineUpdateSeen =
  | {
      kind: 'status'
      /** The machine's own version check, asked only when nothing else can prove the end. */
      current: boolean | null
      receipt: UpdateReceiptDetail | null
      status: ActionStatusResponse
    }
  /** The machine rejected this app's session: asking again could only open sign-in windows. */
  | { kind: 'sign-in' }
  | { kind: 'unreachable' }

type SeenStatus = Extract<MachineUpdateSeen, { kind: 'status' }>

const SILENT_LIMIT_MS = 15 * 60_000
const WATCHED_LIMIT_MS = 60 * 60_000
// The receipt says "running" but no process is: the machine most likely lost power mid-update.
const ORPHAN_LIMIT_MS = 10 * 60_000
const POLL_MS = [2_000, 2_000, 4_000, 8_000, 15_000]

const START_HEADER = '=== hermes-update started '
const LOCKED_LINE = 'Another Hermes update is already running'

// `record_stage` marks the END of a stage, so an ended stage means the one after it is under way.
const STEP_AFTER: Partial<Record<string, MachineUpdateStep>> = {
  apply: 3,
  build: 5,
  deps: 4,
  restart: 5,
  snapshot: 2,
  verify: 5
}

const LIVE: ReadonlySet<MachineUpdatePhase> = new Set(['starting', 'updating', 'waiting'])

export const isLive = (run: Pick<MachineUpdateRun, 'phase'>): boolean => LIVE.has(run.phase)

/** The wait before the next question, by how many in a row went unanswered. */
export const pollDelayMs = (silentPolls: number): number => POLL_MS[Math.min(silentPolls, POLL_MS.length - 1)]!

/** The step under way, or null when the machine records no stages. */
export function stepFromStages(stages: UpdateReceiptDetail['stages']): MachineUpdateStep | null {
  return stages
    ? stages.reduce<MachineUpdateStep>(
        (step, { name }) => Math.max(step, STEP_AFTER[name] ?? 1) as MachineUpdateStep,
        1
      )
    : null
}

const settle = (
  run: MachineUpdateRun,
  phase: MachineUpdatePhase,
  reason: MachineUpdateReason | null = null
): MachineUpdateRun => ({ ...run, phase, reason })

/** The finished receipt's verdict, or null while it proves nothing. */
function judgeReceipt(run: MachineUpdateRun, receipt: UpdateReceiptSummary): MachineUpdateRun | null {
  switch (receipt.outcome) {
    case 'noop':

    case 'partial':

    case 'success':
      return receipt.finished_at
        ? { ...settle(run, 'done'), owed: Boolean(receipt.followups?.length || receipt.user_action) }
        : null

    case 'failed':

    case 'refused':
      return receipt.finished_at ? settle(run, 'failed', 'exit') : null

    // Written when the NEXT update finds this one dead, so it carries no finish time.
    case 'interrupted':
      return settle(run, 'failed', 'exit')

    default:
      return null
  }
}

/** Our run was turned away because an update already held that machine. Only what follows our own
 *  start line counts: the log's tail can still hold an older run's refusal. */
function turnedAwayByAnotherUpdate({ status }: SeenStatus): boolean {
  const start = status.lines.findLastIndex(line => line.startsWith(START_HEADER))

  return Boolean(status.exit_code) && start >= 0 && status.lines.slice(start).some(line => line.includes(LOCKED_LINE))
}

function judgeRunning(run: MachineUpdateRun, seen: SeenStatus): MachineUpdateRun {
  if (seen.status.waiting_for_idle) {
    return { ...run, phase: 'waiting', reason: null, waitingCount: seen.status.active_work?.length ?? 0 }
  }

  return { ...run, phase: 'updating', reason: null, step: laterStep(run, seen.receipt) }
}

/** Steps only move forward, and only this run's own receipt moves them. */
function laterStep(run: MachineUpdateRun, receipt: null | UpdateReceiptDetail): MachineUpdateStep | null {
  // Unread, or from a Hermes that does not say whose receipt it is.
  if (!run.actionId || receipt?.action_id === undefined) {
    return run.step
  }

  // Still an earlier run's: this machine records steps, and ours has ended none yet.
  const seen = receipt.action_id === run.actionId ? stepFromStages(receipt.stages) : 1

  return seen === null || (run.step ?? 0) > seen ? run.step : seen
}

/** Still open with nothing behind it: only so much more patience. */
function orphaned(run: MachineUpdateRun, watchedMs: number): MachineUpdateRun {
  const orphanMs = run.orphanMs + watchedMs

  return orphanMs >= ORPHAN_LIMIT_MS ? settle({ ...run, orphanMs }, 'unknown', 'timeout') : { ...run, orphanMs }
}

function judgeStopped(run: MachineUpdateRun, seen: SeenStatus, watchedMs: number): MachineUpdateRun {
  const { status } = seen
  const receipt = status.receipt
  const ourReceiptOpen = Boolean(run.actionId) && receipt?.action_id === run.actionId && receipt?.outcome === 'running'

  if (turnedAwayByAnotherUpdate(seen)) {
    // It holds the machine before it opens its receipt: a closed one is of an update before it.
    return receipt?.started_at && receipt.outcome === 'running'
      ? { ...run, borrowedReceipt: receipt.started_at, phase: 'updating', step: null }
      : orphaned({ ...run, phase: 'updating', step: null }, watchedMs)
  }

  if (status.exit_code) {
    return settle(run, 'failed', 'exit')
  }

  if (ourReceiptOpen) {
    // "Update complete" prints before the last restart, so exit 0 alone is not the end.
    const open = { ...run, step: laterStep(run, seen.receipt) }

    return status.exit_code === null ? orphaned(open, watchedMs) : { ...open, orphanMs: 0 }
  }

  // An older Hermes: its exit code or completion line, then its own version check, are all it has.
  if (status.exit_code === 0 || completedAfterRestart(status, run.actionId ?? undefined)) {
    return settle(run, 'done')
  }

  return !run.actionId && seen.current ? settle(run, 'done') : run
}

function judgeStatus(run: MachineUpdateRun, seen: SeenStatus, watchedMs: number): MachineUpdateRun {
  const { status } = seen
  const receipt = status.receipt

  if (run.borrowedReceipt) {
    return (receipt?.started_at === run.borrowedReceipt && judgeReceipt(run, receipt)) || run
  }

  if (status.cancelled) {
    return settle(run, 'cancelled')
  }

  const proven = receipt && run.actionId && receipt.action_id === run.actionId ? judgeReceipt(run, receipt) : null

  if (proven) {
    return proven
  }

  if (run.actionId && status.action_id && status.action_id !== run.actionId) {
    return settle(run, 'unknown', 'superseded')
  }

  return status.running ? judgeRunning(run, seen) : judgeStopped(run, seen, watchedMs)
}

/** The run after one more look. `watchedMs` is the watched time since the last one (0 right after a
 *  launch or a sleep, so the machine is always asked once before a limit can end the run). */
export function decideMachineUpdate(
  run: MachineUpdateRun,
  seen: MachineUpdateSeen,
  watchedMs: number
): MachineUpdateRun {
  if (!isLive(run)) {
    return run
  }

  if (seen.kind === 'sign-in') {
    return settle(run, 'sign-in')
  }

  const silentMs = seen.kind === 'unreachable' ? run.silentMs + watchedMs : 0
  const judged = seen.kind === 'unreachable' ? run : judgeStatus(run, seen, watchedMs)
  const observedMs = judged.phase === 'waiting' ? run.observedMs : run.observedMs + watchedMs
  const next = { ...judged, observedMs, silentMs }

  return isLive(next) && watchedMs > 0 && (silentMs >= SILENT_LIMIT_MS || observedMs >= WATCHED_LIMIT_MS)
    ? settle(next, 'unknown', 'timeout')
    : next
}
