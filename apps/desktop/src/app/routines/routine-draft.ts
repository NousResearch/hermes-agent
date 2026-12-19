import type { AutomationBlueprint, CronJob, CronJobCreatePayload, CronJobUpdates } from '@/hermes'

import {
  cronEditorUpdates,
  cronModelChoiceValue,
  jobIsScriptOnly,
  parseCronModelChoiceValue
} from '../cron/cron-job-model'
import { type CatchUpChoice, catchUpChoice, catchUpValue } from '../cron/run-control'

import { deliveryTargets, remembersLastRun, runLimit, withRememberLastRun } from './routine-model'
import { composeSchedule, pickForSchedule, type SchedulePick } from './routine-schedule'

// The routine sheet's form state and its translation to the existing create/update payloads. Edits
// go through the same `cronEditorUpdates` the classic editor uses, so a field the user did not touch
// is never rewritten; the redesign's extra fields (run limit, remember last run) are sent only when
// they changed.

/** Radix selects reject '', so "follow the default model" rides this sentinel (as in the classic editor). */
export const MODEL_DEFAULT = '__default__'

export interface RoutineDraft {
  /** The machine it runs on: null is the one the Routines page shows (routine-host.ts). */
  connectionId: null | string
  profile: string
  name: string
  prompt: string
  /** null until a frequency is picked: a new routine starts with none. */
  pick: null | SchedulePick
  deliver: string
  /** `cronModelChoiceValue(provider, model)` or MODEL_DEFAULT. */
  model: string
  catchUp: CatchUpChoice
  /** Digits, '' = no limit. */
  runLimit: string
  remember: boolean
  /** A template's own skills, which its instruction relies on. */
  skills: string[]
}

export function blankDraft(profile: string): RoutineDraft {
  return {
    catchUp: 'default',
    connectionId: null,
    deliver: 'local',
    model: MODEL_DEFAULT,
    name: '',
    pick: null,
    profile,
    prompt: '',
    remember: false,
    runLimit: '',
    skills: []
  }
}

/** A template's routine, its defaults filled in: the job the backend says they make (`prefill`), or,
 *  from a backend that predates it, its name and description. "origin" (the chat a routine was set up
 *  from) means nothing to a sheet, so it starts with nothing selected: kept in Runs. */
export function draftFromTemplate(template: AutomationBlueprint, base: RoutineDraft, nowMs = Date.now()): RoutineDraft {
  const prefill = template.prefill
  const deliver = prefill?.deliver && prefill.deliver !== 'origin' ? prefill.deliver : 'local'

  return {
    ...base,
    deliver,
    name: prefill?.name || template.title,
    pick: prefill ? pickForSchedule({ expr: prefill.schedule, kind: 'cron' }, prefill.schedule, nowMs) : base.pick,
    prompt: prefill?.prompt || template.description,
    skills: prefill?.skills ?? []
  }
}

export function draftFromJob(job: CronJob, nowMs = Date.now()): RoutineDraft {
  const model = (job.model ?? '').trim()
  const limit = runLimit(job)

  return {
    catchUp: catchUpChoice(job.catch_up),
    connectionId: null,
    deliver: (job.deliver ?? '').trim() || 'local',
    model: model ? cronModelChoiceValue((job.provider ?? '').trim(), model) : MODEL_DEFAULT,
    name: (job.name ?? '').trim(),
    pick: pickForSchedule(job.schedule, job.schedule_display ?? '', nowMs),
    profile: job.profile ?? '',
    prompt: job.prompt ?? '',
    remember: remembersLastRun(job),
    runLimit: limit === null ? '' : String(limit),
    // Only a copy to another machine sends them (copyPayload); an edit never rewrites them.
    skills: job.skills ?? []
  }
}

export type DraftError = 'prompt' | 'schedule'

export function validateDraft(draft: RoutineDraft, job?: CronJob): DraftError | null {
  if (!draft.pick || !composeSchedule(draft.pick)) {
    return 'schedule'
  }

  return !draft.prompt.trim() && !(job && jobIsScriptOnly(job)) ? 'prompt' : null
}

function limitValue(text: string): null | number {
  const value = Number.parseInt(text, 10)

  return Number.isFinite(value) && value > 0 ? value : null
}

function modelFields(draft: RoutineDraft): { model: string; provider: string } {
  const choice = draft.model === MODEL_DEFAULT ? null : parseCronModelChoiceValue(draft.model)

  return { model: choice?.model ?? '', provider: choice?.provider ?? '' }
}

export function createPayload(draft: RoutineDraft): CronJobCreatePayload {
  const { model, provider } = modelFields(draft)
  const limit = limitValue(draft.runLimit)
  const catchUp = catchUpValue(draft.catchUp)

  return {
    deliver: draft.deliver || 'local',
    prompt: draft.prompt.trim(),
    schedule: draft.pick ? composeSchedule(draft.pick) : '',
    ...(draft.name.trim() ? { name: draft.name.trim() } : {}),
    ...(draft.skills.length ? { skills: draft.skills } : {}),
    ...(model ? { model, provider: provider || undefined } : {}),
    ...(catchUp === null ? {} : { catch_up: catchUp }),
    ...(limit === null ? {} : { repeat: limit }),
    ...(draft.remember ? { context_from: ['self'] } : {})
  }
}

/** The schedule the store receives. An untouched one goes back as stored, so a natural phrase is
 *  never re-parsed and a one-shot keeps its instant verbatim (recomposing YYYY-MM-DDTHH:MM would
 *  drop its seconds and offset). */
function scheduleValue(draft: RoutineDraft, job: CronJob): string {
  const schedule = draft.pick ? composeSchedule(draft.pick) : ''
  const before = draftFromJob(job).pick
  const stored = before ? composeSchedule(before) : ''

  if (schedule !== stored) {
    return schedule
  }

  return job.schedule?.kind === 'once' ? (job.schedule.run_at ?? schedule) : (job.schedule?.expr ?? schedule)
}

const CRON_EXPR = /^\S+(\s+\S+){4}$/

/** A routine whose runs depend on a file or check on its own machine: a copy without them would be a
 *  different routine (an agent run every tick instead of only on a change), so it is never copied. */
export function copyBlocked(job: CronJob): boolean {
  return Boolean(job.script || job.no_agent || job.monitor_script || job.monitor_url)
}

/** Where failures go besides the channels `draft` already sends to (and so already checked on the
 *  chosen machine): a failure-only channel that machine may lack. */
export function failureOnlyTargets(draft: RoutineDraft, job: CronJob): string[] {
  const sent = new Set(deliveryTargets(draft.deliver))

  return deliveryTargets(job.failure_deliver).filter(target => !sent.has(target))
}

/** A copy of `job` as `draft` shows it, for another machine. Everything that means the same there
 *  travels; never its script or monitor (copyBlocked), folder or other routines' results
 *  (routine-host.ts blocks those first), nor the chat it was set up from. The sheet sends it through
 *  the paused-creation route, which pauses it in the same request. */
export function copyPayload(draft: RoutineDraft, job: CronJob): CronJobCreatePayload {
  if (copyBlocked(job)) {
    throw new Error('A routine that runs a script or monitor cannot be copied to another machine.')
  }

  // A custom endpoint belongs to the pinned model: it goes only while the copy keeps that model.
  const keepsModel = draft.model !== MODEL_DEFAULT && draft.model === draftFromJob(job).model
  const failureDeliver = (job.failure_deliver ?? '').trim()
  const schedule = scheduleValue(draft, job)
  // The catch-up window only exists for a cron cadence; the store refuses it on a one-shot or interval.
  const stillCron = schedule === job.schedule?.expr ? job.schedule?.kind === 'cron' : CRON_EXPR.test(schedule)
  const grace = job.grace_minutes ?? null

  return {
    ...createPayload(draft),
    schedule,
    ...(job.enabled_toolsets ? { enabled_toolsets: job.enabled_toolsets } : {}),
    ...(job.timezone ? { timezone: job.timezone } : {}),
    ...(failureDeliver ? { failure_deliver: failureDeliver } : {}),
    ...(job.reasoning_effort ? { reasoning_effort: job.reasoning_effort } : {}),
    ...(grace !== null && stillCron ? { grace_minutes: grace } : {}),
    ...(typeof job.wrap_response === 'boolean' ? { wrap_response: job.wrap_response } : {}),
    ...(keepsModel && job.base_url ? { base_url: job.base_url } : {})
  }
}

export function updatePayload(draft: RoutineDraft, job: CronJob): CronJobUpdates {
  const before = draftFromJob(job)

  const updates = cronEditorUpdates(
    {
      ...modelFields(draft),
      catchUp: draft.catchUp === before.catchUp ? undefined : catchUpValue(draft.catchUp),
      deliver: draft.deliver || 'local',
      name: draft.name.trim(),
      prompt: draft.prompt,
      schedule: scheduleValue(draft, job)
    },
    { scriptOnlyJob: jobIsScriptOnly(job) }
  )

  if (draft.runLimit !== before.runLimit) {
    updates.repeat = limitValue(draft.runLimit)
  }

  if (draft.remember !== before.remember) {
    updates.context_from = withRememberLastRun(job.context_from, draft.remember)
  }

  return updates
}
