export interface CronJob {
  /** A custom endpoint the pinned model is served from. */
  base_url?: null | string
  /** Missed-run policy: true runs one catch-up, false skips; null/absent follows the default. */
  catch_up?: boolean | null
  /** Jobs whose last output is injected into each run; `"self"` is the job's own previous run. */
  context_from?: null | string[]
  deliver?: null | string
  enabled: boolean
  /** Toolsets each run may use ([] = none); absent = the agent's own. */
  enabled_toolsets?: null | string[]
  /** Where failed runs are reported (`deliver` grammar); absent = wherever results go. */
  failure_deliver?: null | string
  /** Consecutive failed runs, reset by a success. */
  failure_streak?: number
  /** Minutes a missed run may still catch up (0 = never); absent = the default window. */
  grace_minutes?: null | number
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
  /** A script run before each tick; the agent runs only when its output changed. */
  monitor_script?: null | string
  /** A URL fetched before each tick; the agent runs only when it changed. */
  monitor_url?: null | string
  name?: null | string
  next_run_at?: null | string
  no_agent?: boolean
  profile?: string
  prompt?: null | string
  provider?: null | string
  /** Per-routine reasoning effort pin; absent = the agent's own. */
  reasoning_effort?: null | string
  /** Run limit: `times` null = no limit; `completed` counts the runs so far. */
  repeat?: CronJobRepeat | null
  schedule?: CronJobSchedule
  schedule_display?: null | string
  script?: null | string
  skill?: null | string
  skills?: null | string[]
  state?: null | string
  /** IANA zone pinning the schedule's wall clock; absent = the agent's zone. */
  timezone?: null | string
  /** Header/footer around delivered results; absent = the agent's setting. */
  wrap_response?: boolean | null
  /** A folder on the routine's machine whose AGENTS.md each run loads. */
  workdir?: null | string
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
  base_url?: string
  catch_up?: boolean
  context_from?: string[]
  deliver?: string
  enabled_toolsets?: string[]
  /** Where failed runs are reported; omitted = wherever results go. */
  failure_deliver?: string
  grace_minutes?: number
  model?: string
  name?: string
  /** Created paused: it never fires until resumed. */
  paused?: boolean
  prompt: string
  provider?: string
  reasoning_effort?: string
  repeat?: number
  schedule: string
  /** Skills each run loads first (a template's own, kept when the routine starts from it). */
  skills?: string[]
  timezone?: string
  wrap_response?: boolean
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
