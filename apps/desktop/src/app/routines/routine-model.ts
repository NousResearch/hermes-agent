import type { CronJob, CronRunRow, SessionInfo } from '@/hermes'

import { parseCronDeliveryTargets } from '../cron/cron-job-model'
import { jobDeliveryFailed, jobLastRunFailed, jobState, jobTitle, nextRunOverdueMs } from '../cron/job-state'
import { jobRunInFlight } from '../cron/run-control'

// What the Routines page derives from a job record: its group in the panel, the status chip, the
// reason it needs attention, where its results go, and the outcome chip of each run. Pure, so the
// rules are tested as data (routine-model.test.ts).

/** Why a routine needs attention (proposal point 3: "Problems first"). */
export type RoutineIssue = 'delivery' | 'failed' | 'overdue'

export type RoutineGroup = 'attention' | 'external' | 'finished' | 'paused' | 'scheduled'

export const ROUTINE_GROUPS: readonly RoutineGroup[] = ['attention', 'scheduled', 'external', 'paused', 'finished']

export type RoutineStatus = 'delivery' | 'failed' | 'finished' | 'on' | 'overdue' | 'paused' | 'running'

const RESTING = new Set(['completed', 'disabled', 'paused'])

/** A routine that is not expected to fire again on its own: paused, switched off, or done. */
function resting(job: CronJob): boolean {
  return RESTING.has(jobState(job))
}

/**
 * The problem a routine has, if any: its newest run failed, ran but did not reach its destination, or
 * a scheduled slot sat in the past beyond the scheduler's grace (no scheduler is ticking). A run in
 * flight supersedes the previous result, as it does for the chat sidebar's attention. A dismissed
 * failure is no longer a problem; an overdue slot is a live condition, so it still is.
 */
export function routineIssue(job: CronJob, nowMs = Date.now()): null | RoutineIssue {
  if (jobRunInFlight(job)) {
    return null
  }

  if (!job.failure_dismissed && jobLastRunFailed(job)) {
    return 'failed'
  }

  if (!job.failure_dismissed && jobDeliveryFailed(job)) {
    return 'delivery'
  }

  return nextRunOverdueMs(job, nowMs) === null ? null : 'overdue'
}

/** Whether the routine's problem is one finished run that can be dismissed. A routine the scheduler can no
 *  longer schedule (`error` with no next run) keeps its warning: no later run would bring it back. */
export function routineFailureDismissible(job: CronJob, nowMs = Date.now()): boolean {
  if (jobState(job) === 'error' && !job.next_run_at) {
    return false
  }

  const issue = routineIssue(job, nowMs)

  return (issue === 'failed' || issue === 'delivery') && Boolean(job.latest_execution?.id || job.last_run_at)
}

/** Paused or switched off: filed under Paused, and offered Resume rather than Pause. */
export function routinePaused(job: CronJob): boolean {
  const state = jobState(job)

  return state === 'paused' || state === 'disabled'
}

const RECURRING = new Set(['cron', 'interval'])

/** True when the scheduler holds no further run for the routine: it finished, or it is a one-off
 *  whose run failed. A recurring routine in `error` still has its schedule. The scheduler refuses
 *  to pause or resume the first kind (cron/jobs.py `pause_job`), so the page does not offer it. */
export function routineSpent(job: CronJob): boolean {
  const state = jobState(job)

  return state === 'completed' || (state === 'error' && !RECURRING.has(job.schedule?.kind ?? ''))
}

/** Whether the next run on show depends on an external scheduler, whatever group the routine is in. */
export function nextRunIsExternal(job: CronJob): boolean {
  return Boolean(job.external_scheduler && job.next_run_at) && !resting(job)
}

export function routineGroup(job: CronJob, nowMs = Date.now()): RoutineGroup {
  if (routineIssue(job, nowMs)) {
    return 'attention'
  }

  if (jobState(job) === 'completed') {
    return 'finished'
  }

  if (routinePaused(job)) {
    return 'paused'
  }

  // Not a problem: it is on, but nothing here knows whether the external scheduler holds the next run.
  return job.external_scheduler ? 'external' : 'scheduled'
}

/** Every routine in the panel's order: its groups top to bottom, each by title. */
export function routinesInPanelOrder(jobs: readonly CronJob[], nowMs = Date.now()): CronJob[] {
  const groups = groupRoutines(jobs, nowMs)

  return ROUTINE_GROUPS.flatMap(group => groups[group])
}

/** The routine the list lands on once `key` leaves it: the one after it, else the one before. */
export function neighbourInList<T>(list: readonly T[], isGone: (item: T) => boolean): T | null {
  const index = list.findIndex(isGone)

  if (index < 0) {
    return list[0] ?? null
  }

  return list[index + 1] ?? list[index - 1] ?? null
}

export function routineNeedsAttention(job: CronJob, nowMs = Date.now()): boolean {
  return routineIssue(job, nowMs) !== null
}

/** The panel's groups, each sorted by title; a group with nothing in it is left out by the caller. */
export function groupRoutines(jobs: readonly CronJob[], nowMs = Date.now()): Record<RoutineGroup, CronJob[]> {
  const groups: Record<RoutineGroup, CronJob[]> = {
    attention: [],
    external: [],
    finished: [],
    paused: [],
    scheduled: []
  }

  for (const job of jobs) {
    groups[routineGroup(job, nowMs)].push(job)
  }

  for (const group of ROUTINE_GROUPS) {
    groups[group].sort(compareRoutines)
  }

  return groups
}

export function compareRoutines(a: CronJob, b: CronJob): number {
  return jobTitle(a).localeCompare(jobTitle(b)) || (a.profile ?? '').localeCompare(b.profile ?? '')
}

/** The one chip a routine wears: a live run first, then a problem, then its schedule state. */
export function routineStatus(job: CronJob, live: boolean, nowMs = Date.now()): RoutineStatus {
  if (live) {
    return 'running'
  }

  const issue = routineIssue(job, nowMs)

  if (issue) {
    return issue
  }

  const state = jobState(job)

  return state === 'completed' ? 'finished' : resting(job) ? 'paused' : 'on'
}

/** Chip tone by status: problems in the danger family, a live run in the brand selection. */
export const STATUS_TONE: Record<RoutineStatus, 'bad' | 'good' | 'muted' | 'running' | 'warn'> = {
  delivery: 'warn',
  failed: 'bad',
  finished: 'muted',
  on: 'good',
  overdue: 'warn',
  paused: 'muted',
  running: 'running'
}

/** The panel's search: every word of the query in the title, instruction, agent or schedule. */
export function filterRoutines(
  jobs: readonly CronJob[],
  query: string,
  agentLabel: (profile: string) => string
): CronJob[] {
  const words = query.trim().toLowerCase().split(/\s+/).filter(Boolean)

  return jobs
    .filter(job => {
      if (!words.length) {
        return true
      }

      const haystack = [jobTitle(job), job.prompt ?? '', agentLabel(job.profile ?? ''), job.schedule_display ?? '']
        .join(' ')
        .toLowerCase()

      return words.every(word => haystack.includes(word))
    })
    .sort(compareRoutines)
}

/** `[bot:name] ` is the Bots plugin's routine-name namespace, not part of what the user called it. */
const BOT_NAMESPACE = /^\[bot:[a-z0-9][a-z0-9_-]*\]\s*/i

export function routineTitle(job: CronJob): string {
  const title = jobTitle(job)

  return title.replace(BOT_NAMESPACE, '') || title
}

/** A routine's stored name split into the Bots namespace tag (the plugin scopes its routines by it)
 *  and the part the user named; both '' when absent. */
export function routineNameParts(name: null | string | undefined): { label: string; tag: string } {
  const stored = (name ?? '').trim()
  const tag = BOT_NAMESPACE.exec(stored)?.[0] ?? ''

  return { label: stored.slice(tag.length), tag: tag.trim() }
}

/** The stored name for `label`, keeping the routine's namespace tag. */
export function withRoutineNameTag(tag: string, label: string): string {
  return tag ? `${tag} ${label}` : label
}

// ── Delivery ──────────────────────────────────────────────────────────────────────────────────────

/** Where a routine sends its results, as target ids. `local` is "save only" (every run is kept in
 *  Runs anyway), so it is the empty selection, not a destination. */
export function deliveryTargets(deliver: null | string | undefined): string[] {
  return parseCronDeliveryTargets(deliver ?? '').filter(target => target !== 'local')
}

/** Toggle one destination; nothing left selected is `local` (save only), never an empty string. */
export function toggleDelivery(deliver: string, target: string, checked: boolean): string {
  const current = deliveryTargets(deliver)
  const next = checked ? [...new Set([...current, target])] : current.filter(candidate => candidate !== target)

  return next.length ? next.join(',') : 'local'
}

/** A delivery target that names the routine's agent's own chat (`bot-chat` or `bot-chat:<profile>`). */
export function agentChatTarget(target: string): null | string {
  if (target === 'bot-chat') {
    return ''
  }

  return target.startsWith('bot-chat:') ? target.slice('bot-chat:'.length) : null
}

// ── Advanced fields ───────────────────────────────────────────────────────────────────────────────

const SELF = 'self'

/** "Remember last run": the job's own previous output is injected into each run (`context_from: self`). */
export function remembersLastRun(job: Pick<CronJob, 'context_from'> | null | undefined): boolean {
  return Boolean(job?.context_from?.some(ref => ref.trim().toLowerCase() === SELF))
}

/** The job's context refs with `self` added or removed, keeping any chain to another job. */
export function withRememberLastRun(refs: null | readonly string[] | undefined, on: boolean): string[] {
  const others = (refs ?? []).filter(ref => ref.trim().toLowerCase() !== SELF)

  return on ? [...others, SELF] : others
}

export function runLimit(job: Pick<CronJob, 'repeat'> | null | undefined): null | number {
  const times = job?.repeat?.times

  return typeof times === 'number' && times > 0 ? times : null
}

// ── Results worth announcing ─────────────────────────────────────────────────────────────────────

interface RoutineResult {
  job: CronJob
  failure: 'delivery' | 'failed' | null
  runAt: number
  /** This exact run: a newer run of any routine is news again, the same run is not. */
  revision: string
}

/** Only successes need confirmed output. A silent tick or a run predating last_run_silent
 *  has nothing to show, but a failed attempt may never have produced output at all. */
function routineResult(job: CronJob): null | RoutineResult {
  const execution = job.latest_execution

  if (!execution || (execution.status !== 'completed' && execution.status !== 'failed')) {
    return null
  }

  const failure = jobLastRunFailed(job) ? 'failed' : jobDeliveryFailed(job) ? 'delivery' : null

  if (failure && (job.failure_dismissed || jobRunInFlight(job))) {
    return null
  }

  if (!failure && (job.last_run_silent !== false || job.last_status === 'delivery_failed')) {
    return null
  }

  return {
    job,
    failure,
    runAt: Date.parse(job.last_run_at ?? '') || 0,
    revision: `${job.profile ?? ''}\u0000${job.id}\u0000${execution.id}`
  }
}

/** Keep the newest failure separate so a later success cannot hide it. */
export function latestRoutineResults(jobs: readonly CronJob[]) {
  const latest: Record<'failure' | 'success', null | RoutineResult> = { failure: null, success: null }

  for (const job of jobs) {
    const result = routineResult(job)

    if (!result) {
      continue
    }

    const kind = result.failure ? 'failure' : 'success'
    const newest = latest[kind]

    if (
      !newest ||
      result.runAt > newest.runAt ||
      (result.runAt === newest.runAt && compareRoutines(job, newest.job) < 0)
    ) {
      latest[kind] = result
    }
  }

  return latest
}

// ── Runs ──────────────────────────────────────────────────────────────────────────────────────────

export type RunChip = 'delivery' | 'failed' | 'missed' | 'running' | 'stopped' | 'succeeded'

const EXECUTION_CHIP: Record<string, RunChip> = {
  cancelled: 'stopped',
  claimed: 'running',
  failed: 'failed',
  missed: 'missed',
  running: 'running'
}

/**
 * A run's outcome chip, only where the backend says so: a run the scheduler still owns is running; a
 * matched terminal outcome belongs to that row, even after a newer attempt. Older backends can
 * still supply a status title or a matching latest execution; never guess an outcome otherwise.
 */
export function runChip(run: CronRunRow, job: Pick<CronJob, 'latest_execution'>): null | RunChip {
  if (run.source === 'cron' && run.ended_at == null && run.scheduler_owned) {
    return 'running'
  }

  const latest = job.latest_execution
  const sameExecution = latest && run.cron_execution_id && run.cron_execution_id === latest.id ? latest : null
  const outcome = run.execution_outcome

  if (outcome) {
    // Delivery can settle after the run. The job may have refreshed before the history query;
    // do not turn a confirmed delivery failure back into success while either snapshot catches up.
    const delivery = outcome.delivery_outcome
    if (
      outcome.status === 'completed' &&
      (!delivery || delivery === 'queued') &&
      sameExecution?.status === 'completed' &&
      sameExecution.delivery_outcome === 'failed'
    ) {
      return 'delivery'
    }

    return executionChip(outcome)
  }

  const output = outputRunStatus(run)

  if (output) {
    return output.chip
  }

  return sameExecution ? executionChip(sameExecution) : null
}

function executionChip(execution: { delivery_outcome?: null | string; status: string }): null | RunChip {
  if (execution.status === 'completed') {
    return execution.delivery_outcome === 'failed' ? 'delivery' : 'succeeded'
  }

  return EXECUTION_CHIP[execution.status] ?? null
}

/** Chip tone per outcome: problems in the danger family, a live run in the brand selection. */
export const RUN_TONE: Record<RunChip, 'bad' | 'good' | 'muted' | 'running' | 'warn'> = {
  delivery: 'warn',
  failed: 'bad',
  missed: 'warn',
  running: 'running',
  stopped: 'muted',
  succeeded: 'good'
}

/** The backend titles a run it reports itself as `<STATUS> · <reason>` (`_execution_status_title`, the
 *  metadata row's `_cron_output_status_label`); read its status and reason back from the title. */
const OUTPUT_TITLE = /^([A-Za-z][A-Za-z ]*) · ([\s\S]*)$/

const OUTPUT_CHIP: Record<string, RunChip> = {
  CANCELLED: 'stopped',
  COMPLETED: 'succeeded',
  'DELIVERY FAILED': 'delivery',
  ERROR: 'failed',
  FAILED: 'failed',
  MISSED: 'missed',
  OK: 'succeeded',
  SUCCEEDED: 'succeeded'
}

/** The status a title names, if it names one; anything else (a chat's own title) is not a verdict. */
export function outputRunStatus(run: Pick<SessionInfo, 'title'>): { chip: RunChip; reason: string } | null {
  const match = OUTPUT_TITLE.exec(run.title ?? '')

  if (!match) {
    return null
  }

  const chip = OUTPUT_CHIP[match[1].trim().toUpperCase()]

  return chip ? { chip, reason: match[2] } : null
}

/** Seconds a closed run took, or null when the row cannot say. */
export function runDurationSeconds(run: Pick<SessionInfo, 'ended_at' | 'source' | 'started_at'>): null | number {
  if (run.source !== 'cron' || run.ended_at == null || !run.started_at) {
    return null
  }

  const seconds = run.ended_at - run.started_at

  return seconds >= 0 ? seconds : null
}
