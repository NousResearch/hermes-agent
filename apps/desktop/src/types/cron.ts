export interface CronJob {
  /** Missed-run policy: true runs one catch-up, false skips; null/absent follows the default. */
  catch_up?: boolean | null
  /** Jobs whose last output is injected into each run; `"self"` is the job's own previous run. */
  context_from?: null | string[]
  deliver?: null | string
  enabled: boolean
  /** Consecutive failed runs, reset by a success. */
  failure_streak?: number
  id: string
  last_delivery_error?: null | string
  last_error?: null | string
  last_run_at?: null | string
  /** The newest run produced nothing to show (`[SILENT]`, a monitor `no_change`, an empty/gated
   *  script). Absent on runs recorded before the flag existed. */
  last_run_silent?: boolean | null
  last_status?: null | string
  /** The job's newest ledger attempt (``cron.jobs.list_jobs``); claimed/running = a run in flight. */
  latest_execution?: CronJobExecution | null
  /** The newest claimed/running attempt under a live owner, even when a newer refused row is latest. */
  live_execution?: CronJobExecution | null
  model?: null | string
  name?: null | string
  next_run_at?: null | string
  no_agent?: boolean
  profile?: string
  prompt?: null | string
  provider?: null | string
  /** Run limit: `times` null = no limit; `completed` counts the runs so far. */
  repeat?: CronJobRepeat | null
  schedule?: CronJobSchedule
  schedule_display?: null | string
  script?: null | string
  skill?: null | string
  skills?: null | string[]
  state?: null | string
}

export interface CronJobExecution {
  claimed_at?: null | string
  delivery_outcome?: null | string
  error?: null | string
  id: string
  status: string
}

/** POST /api/cron/jobs/{id}/cancel: ``cancelled`` is false when no run was in flight. */
export interface CronCancelResult {
  cancelled: boolean
  detail?: string
  execution_id?: null | string
  job_id: string
}

export interface CronJobRepeat {
  completed?: number
  times?: null | number
}

export interface CronJobCreatePayload {
  catch_up?: boolean
  context_from?: string[]
  deliver?: string
  model?: string
  name?: string
  prompt: string
  provider?: string
  repeat?: number
  schedule: string
  /** Skills each run loads first (a template's own, kept when the routine starts from it). */
  skills?: string[]
}

export interface CronJobSchedule {
  display?: string
  expr?: string
  kind?: string
  /** `interval` schedules. */
  minutes?: number
  /** `once` schedules: the ISO instant, in the scheduler's zone. */
  run_at?: string
}

export interface CronJobUpdates {
  catch_up?: boolean | null
  context_from?: string[]
  deliver?: string
  enabled?: boolean
  model?: null | string
  name?: string
  prompt?: string
  provider?: null | string
  /** A run limit; null clears it. */
  repeat?: null | number
  schedule?: string
}

// A cron delivery target from GET /api/cron/delivery-targets — the single
// source of truth (cron.scheduler.cron_delivery_targets) for where a cron job
// can auto-deliver. Only 'local' plus configured gateway platforms appear; a
// configured platform without a cron home channel comes back with
// home_target_set=false so the UI can flag it.
export interface CronDeliveryTarget {
  home_env_var: null | string
  home_target_set: boolean
  id: string
  name: string
}

// Automation Blueprints — parameterized cron templates with typed slots. The
// backend (cron/blueprint_catalog.py) is the single source of truth; the
// desktop renders each slot as a form field, then instantiates a real cron job
// via the same create_job path as everything else. Shapes mirror the JSON from
// GET /api/cron/blueprints (blueprint_catalog_entry).
export interface AutomationBlueprintField {
  name: string
  type: 'enum' | 'text' | 'time' | 'weekdays'
  label: string
  default: null | string
  options: string[]
  optional: boolean
  /** When false, options are suggestions — any value is accepted. */
  strict?: boolean
  help: string
}

export interface AutomationBlueprint {
  key: string
  title: string
  description: string
  category: string
  tags: string[]
  fields: AutomationBlueprintField[]
  command: string
  appUrl: string
  /** Where it comes from; absent on backends that predate plugin blueprints. */
  source?: 'builtin' | 'plugin'
  /** The registering plugin's name when source is 'plugin' (key is `<plugin>:<key>`). */
  plugin?: null | string
  /** The job its defaults would create (`blueprint_prefill`): null while a required slot has no
   *  default, absent on backends that predate it. */
  prefill?: AutomationBlueprintPrefill | null
}

export interface AutomationBlueprintPrefill {
  deliver: string
  name: string
  prompt: string
  schedule: string
  skills?: string[]
}

/** A pending offer from GET /api/cron/suggestions: an automation (`job`) or a one-off next step
 *  (`step`) whose draft the person edits and sends themselves. */
export interface CronSuggestion {
  id: string
  kind?: 'job' | 'step'
  title: string
  description?: string
  source: string
  status: string
  dedup_key?: string
  draft?: string
  /** The goal a step serves, when its producer named one. */
  goal?: { session_id?: string; title?: string }
  /** The exact arguments scheduling passes to the job (instructions, schedule, deliver, ...). */
  job_spec?: Record<string, unknown> & { prompt?: string; schedule?: string }
  /** A job's effects for the review before scheduling (absent on steps). */
  review?: CronSuggestionReview
}

/** Where a job suggestion's results go and the spec fingerprint its Schedule must echo back. */
export interface CronSuggestionReview {
  /** The deliver value the job will store (`local`, `origin`, `telegram:12345`, ...). */
  deliver: string
  /** That value resolved to concrete chats today; [] = kept locally, null = not resolvable here. */
  targets: { chat_id: string; platform: string; thread_id?: null | string }[] | null
  spec_digest: string
}

/** The profile's `cron.proactive`: `on` (or unset), `off`, or `unavailable` (a value that is neither). */
export type CronSuggestionPolicy = 'off' | 'on' | 'unavailable'

export interface CronSuggestionList {
  /** Offers are listed only when `on`; any other value (or none, from an older backend) shows nothing. */
  policy?: CronSuggestionPolicy
  profile: string
  /** The store's last write; a list with an older revision is stale. */
  revision: string
  suggestions: CronSuggestion[]
}

export type CronSuggestionAccept =
  | { draft: string; goal?: CronSuggestion['goal']; id: string; kind: 'step'; opened: boolean }
  | { id: string; job: CronJob; kind: 'job' }
