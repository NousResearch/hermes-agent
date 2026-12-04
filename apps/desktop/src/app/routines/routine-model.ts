import type { CronJob, SessionInfo } from '@/hermes'

import { parseCronDeliveryTargets } from '../cron/cron-job-model'
import { jobDeliveryFailed, jobLastRunFailed, jobState, jobTitle, nextRunOverdueMs } from '../cron/job-state'
import { jobRunInFlight } from '../cron/run-control'

import { type Frequency, scheduleFrequency } from './routine-schedule'

// What the Routines page derives from a job record: its group in the panel, the status chip, the
// reason it needs attention, where its results go, and the outcome chip of each run. Pure, so the
// rules are tested as data (routine-model.test.ts).

/** Why a routine needs attention (proposal point 3: "Problems first"). */
export type RoutineIssue = 'delivery' | 'failed' | 'overdue'

export type RoutineGroup = 'attention' | 'finished' | 'paused' | 'scheduled'

export const ROUTINE_GROUPS: readonly RoutineGroup[] = ['attention', 'scheduled', 'paused', 'finished']

export type RoutineStatus = 'delivery' | 'failed' | 'finished' | 'on' | 'overdue' | 'paused' | 'running'

const RESTING = new Set(['completed', 'disabled', 'paused'])

/** A routine that is not expected to fire again on its own: paused, switched off, or done. */
function resting(job: CronJob): boolean {
  return RESTING.has(jobState(job))
}

/**
 * The problem a routine has, if any: its newest run failed, ran but did not reach its destination, or
 * a scheduled slot sat in the past beyond the scheduler's grace (no scheduler is ticking). A run in
 * flight supersedes the previous result, as it does for the chat sidebar's attention.
 */
export function routineIssue(job: CronJob, nowMs = Date.now()): null | RoutineIssue {
  if (jobRunInFlight(job)) {
    return null
  }

  if (jobLastRunFailed(job)) {
    return 'failed'
  }

  if (jobDeliveryFailed(job)) {
    return 'delivery'
  }

  return nextRunOverdueMs(job, nowMs) === null ? null : 'overdue'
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

export function routineGroup(job: CronJob, nowMs = Date.now()): RoutineGroup {
  if (routineIssue(job, nowMs)) {
    return 'attention'
  }

  if (jobState(job) === 'completed') {
    return 'finished'
  }

  return routinePaused(job) ? 'paused' : 'scheduled'
}

/** How often a routine fires (see `scheduleFrequency`: intervals and stepped cron count too). */
export function routineFrequency(job: CronJob, nowMs = Date.now()): Frequency {
  return scheduleFrequency(job.schedule, job.schedule_display ?? '', nowMs)
}

// Hourly and daily are the cadences the user wants out of the way; weekdays fires on five days of
// seven, so it is a daily routine in all but name. Weekly, monthly, once and anything unreadable stay.
const FREQUENT = new Set<Frequency>(['daily', 'hourly', 'weekdays'])

/** Fires at least about once a day. A JOB property: a run row carries no schedule to ask. */
export function routineIsFrequent(job: CronJob, nowMs = Date.now()): boolean {
  return FREQUENT.has(routineFrequency(job, nowMs))
}

/** What the Routines list may leave out. Both off shows everything. */
export interface RoutineFilters {
  hideFrequent: boolean
  hidePaused: boolean
}

export const NO_ROUTINE_FILTERS: RoutineFilters = { hideFrequent: false, hidePaused: false }

export const routineFiltersActive = (filters: RoutineFilters): boolean => filters.hideFrequent || filters.hidePaused

/**
 * The routines the filters leave in. A routine that needs attention is never left out, whatever its
 * cadence or state: a failing hourly job or a paused one that last failed is the very thing the list
 * exists to surface (it is filed under Needs attention for the same reason), and a filter must not be
 * a way to stop seeing a problem. Paused means `routinePaused`, so a switched-off routine goes with it.
 */
export function applyRoutineFilters(
  jobs: readonly CronJob[],
  filters: RoutineFilters,
  nowMs = Date.now()
): CronJob[] {
  if (!routineFiltersActive(filters)) {
    return [...jobs]
  }

  return jobs.filter(
    job =>
      routineNeedsAttention(job, nowMs) ||
      !((filters.hidePaused && routinePaused(job)) || (filters.hideFrequent && routineIsFrequent(job, nowMs)))
  )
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
  const groups: Record<RoutineGroup, CronJob[]> = { attention: [], finished: [], paused: [], scheduled: [] }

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

export interface RoutineResult {
  job: CronJob
  /** This exact run: a newer run of any routine is news again, the same run is not. */
  revision: string
}

/**
 * The newest routine run that produced a result: its latest execution finished, the run was not
 * silent, and its result did not fail to reach its destination (the Routines attention dot already
 * covers that). A silent tick ([SILENT], monitor `no_change`, empty/gated script) is bookkeeping
 * only. Runs recorded before `last_run_silent` existed cannot be judged and are left out.
 */
export function latestRoutineResult(jobs: readonly CronJob[]): null | RoutineResult {
  let newest: null | { job: CronJob; runAt: number } = null

  for (const job of jobs) {
    const execution = job.latest_execution

    if (!execution || execution.status !== 'completed' || job.last_run_silent !== false) {
      continue
    }

    if (execution.delivery_outcome === 'failed' || job.last_status === 'delivery_failed') {
      continue
    }

    const runAt = Date.parse(job.last_run_at ?? '') || 0

    if (!newest || runAt > newest.runAt || (runAt === newest.runAt && compareRoutines(job, newest.job) < 0)) {
      newest = { job, runAt }
    }
  }

  if (!newest) {
    return null
  }

  return {
    job: newest.job,
    revision: `${newest.job.profile ?? ''}\u0000${newest.job.id}\u0000${newest.job.latest_execution?.id ?? ''}`
  }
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
 * title the backend wrote for the row carries that verdict, for the newest run and every older one
 * alike; otherwise the job's newest ledger attempt names its own execution's verdict. Any other run
 * carries none (never a guessed "Succeeded").
 */
export function runChip(run: SessionInfo, job: Pick<CronJob, 'latest_execution'>): null | RunChip {
  if (run.source === 'cron' && run.ended_at == null && run.scheduler_owned) {
    return 'running'
  }

  const output = outputRunStatus(run)

  if (output) {
    return output.chip
  }

  const execution = job.latest_execution

  if (!execution || !run.cron_execution_id || run.cron_execution_id !== execution.id) {
    return null
  }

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
