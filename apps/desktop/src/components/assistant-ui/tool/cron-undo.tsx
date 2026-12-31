import { useStore } from '@nanostores/react'
import {
  keepPreviousData,
  type QueryClient,
  useMutation,
  useMutationState,
  useQuery,
  useQueryClient
} from '@tanstack/react-query'

import type { ResolvedOwner } from '@/api/client'
import { deleteCronJob, getCronJobAs, getCronJobsAs, isCronJobGone } from '@/api/cron'
import { useComposerScope } from '@/app/chat/composer/scope'
import { useSessionView } from '@/app/chat/session-view'
import { useRoutineAskCopy } from '@/app/routines/routine-ask-copy'
import { refOf, selectRoutine } from '@/app/routines/routines-store'
import { Button } from '@/components/ui/button'
import { useI18n } from '@/i18n'
import { toolLabels } from '@/lib/connector-tools'
import { requestCronReview } from '@/store/cron'
import { agentBackendProfile } from '@/store/fleet-roster'
import { $cronChangeTick } from '@/store/live-sync'
import { $activeGatewayProfile } from '@/store/profile'
import { ambientGatewayOwnsEverySession } from '@/store/session-owner-resolution'
import { usePortalShell } from '@/store/shell-variant'

// Only the cron tool's own result: a tool_call bridge result is the inner tool's output (a web page,
// an email), so text there must never become a delete button.
const CRON_TOOLS: ReadonlySet<string> = new Set(['cronjob', 'cronjob_manage'])

const JOB_ID = /^[0-9a-f]{6,32}$/

function resultRecord(result: unknown): Record<string, unknown> | undefined {
  if (typeof result === 'string') {
    try {
      return resultRecord(JSON.parse(result))
    } catch {
      return undefined
    }
  }

  return result && typeof result === 'object' ? (result as Record<string, unknown>) : undefined
}

const jobIdOf = (value: unknown) => (typeof value === 'string' && JOB_ID.test(value) ? value : undefined)

/** The job a cron create saved without a card, from its structured `saved_without_card` field (`undo` in
 *  transcripts before it was renamed; tools/cronjob_tools.py);
 *  undefined for anything else, including the same words quoted in a list or a prompt. */
export function cronUndoJobId(toolName: string, result: unknown): string | undefined {
  const record = CRON_TOOLS.has(toolName) ? resultRecord(result) : undefined
  const undo = record?.success === true ? resultRecord(record.saved_without_card ?? record.undo) : undefined

  return jobIdOf(undo?.job_id)
}

/** A chat and its owner, in every cache key: chat and job ids survive copying a profile to another machine. */
type ChatKey = readonly (null | string)[]

/** Where this chat's job requests go: the owner its surface publishes (the opened route, else the owner it
 *  was resumed with), so a copy of the chat on another machine (same chat and job ids) is never mistaken
 *  for it. Null while the owner is unknown. */
function useJobOwner(): null | ResolvedOwner {
  const { connectionId, profile, profileOnly } = useComposerScope()

  if (profile) {
    return { connectionId: profileOnly ? null : connectionId || null, profile }
  }

  // One backend serves everything: older ones leave the profile off their rows.
  return ambientGatewayOwnsEverySession() ? { connectionId: null, profile: $activeGatewayProfile.get() } : null
}

/** What became of a job this chat saved: the Undo clicks on it, and whether it is still there. */
function useSavedJob(jobId: string) {
  const storedId = useStore(useSessionView().$storedId)
  const owner = useJobOwner()
  // The connection shown for a profile-only owner is part of its identity: it moves with the primary.
  const shownOn = useComposerScope().connectionId || null
  const chat: ChatKey = [owner?.connectionId ?? null, owner?.profile ?? null, shownOn, storedId]
  const queryClient = useQueryClient()
  const mutationKey = ['cron-undo', ...chat, jobId]
  const clicks = useMutationState({ filters: { exact: true, mutationKey }, select: click => click.state.status })
  const last = clicks.at(-1)

  const gone = useQuery({
    enabled: Boolean(storedId && owner) && last !== 'pending' && last !== 'success',
    networkMode: 'always',
    queryFn: () => jobIsGone(queryClient, owner!, chat, jobId),
    queryKey: ['cron-undo-gone', ...chat, jobId],
    retry: false,
    // A removed job's id never comes back.
    staleTime: query => (query.state.data ? Infinity : JOBS_STALE_MS)
  })

  return { gone: Boolean(gone.data), last, mutationKey, owner, storedId }
}

/** "Undo" beside a job Hermes saved without a card: removes that job through the job-remove path
 *  (`DELETE /api/cron/jobs/<id>`) on the gateway and profile that own this row's chat.
 *
 *  The click lives in the mutation cache, not the row: a chat closed and reopened mid-delete, or after
 *  it, still shows what happened. After a restart the owner's job store answers instead. */
export function CronUndoAction({ jobId }: { jobId: string }) {
  const { t } = useI18n()
  const copy = t.assistant.approval.schedule
  const queryClient = useQueryClient()
  const { gone, last, mutationKey, owner, storedId } = useSavedJob(jobId)

  // networkMode: a gateway on this machine answers while the computer is offline.
  const undo = useMutation({
    // A click that found no owner says nothing about the chat once it is closed.
    gcTime: owner ? Infinity : 0,
    mutationFn: () => removeForOwner(owner, storedId, jobId),
    mutationKey,
    networkMode: 'always'
  })

  // Absence alone doesn't mean the user clicked Undo: completed reminders age out too.
  if (gone && !last) {
    return null
  }

  if (last === 'success') {
    return <span className="shrink-0 text-(--ui-text-tertiary)" data-slot="cron-undo-done">{copy.undone}</span>
  }

  return (
    <Button
      className={ACTION_CLASS}
      data-slot="cron-undo"
      disabled={last === 'pending'}
      onClick={event => {
        event.stopPropagation()

        if (!queryClient.isMutating({ exact: true, mutationKey })) {
          undo.mutate()
        }
      }}
      size="sm"
      type="button"
      variant="ghost"
    >
      {last === 'error' ? copy.undoFailed : copy.undo}
    </Button>
  )
}

/** "Open routine" beside a job this reply created: the Routines page, at that job on this chat's machine and
 *  agent. Not shown once the job is gone. */
function OpenRoutineAction({ jobId }: { jobId: string }) {
  const copy = useRoutineAskCopy()
  const { gone, last, owner } = useSavedJob(jobId)

  if (!owner?.profile || gone || last === 'success') {
    return null
  }

  const { connectionId, profile } = owner

  return (
    <Button
      className={ACTION_CLASS}
      data-slot="cron-open"
      onClick={() => {
        // A routine carries the name its own machine has for the agent.
        const listedAs = agentBackendProfile({ connectionId: connectionId ?? null, profile }) ?? profile
        selectRoutine(refOf({ connection_id: connectionId, id: jobId, profile: listedAs }))
        requestCronReview()
      }}
      size="sm"
      type="button"
      variant="ghost"
    >
      {copy.openRoutine}
    </Button>
  )
}

const ACTION_CLASS = 'h-5 shrink-0 rounded-md px-1.5 text-[length:calc(0.7rem*var(--conversation-meta-scale,1))]'

const JOBS_STALE_MS = 60_000

async function removeForOwner(owner: null | ResolvedOwner, sessionId: null | string, jobId: string): Promise<void> {
  if (!owner || !sessionId) {
    throw new Error('The chat that saved this job has no known owner')
  }

  try {
    const result = await deleteCronJob(jobId, owner, sessionId)

    if (!result.ok) {
      throw new Error('The job was not removed')
    }
  } catch (error) {
    // Already removed elsewhere, or by a click whose answer was lost.
    if (!isCronJobGone(error)) {
      throw error
    }
  }
}

/** Whether the job was removed, by Undo or anywhere else. One job list per chat covers all its rows; only
 *  a job missing from it is looked up by itself, because the list can predate the job or be another
 *  profile's. A failed read says nothing, so Undo stays. */
async function jobIsGone(
  queryClient: QueryClient,
  owner: ResolvedOwner,
  chat: ChatKey,
  jobId: string
): Promise<boolean> {
  const ids = await queryClient.fetchQuery({
    networkMode: 'always',
    queryFn: async () => (await getCronJobsAs(owner)).map(job => job.id),
    queryKey: ['cron-undo-jobs', ...chat],
    retry: false,
    staleTime: JOBS_STALE_MS
  })

  if (ids.includes(jobId)) {
    return false
  }

  try {
    await getCronJobAs(jobId, owner)

    return false
  } catch (error) {
    if (isCronJobGone(error)) {
      return true
    }

    throw error
  }
}

interface ToolCallLike {
  args?: unknown
  result?: unknown
  toolName?: string
  type: string
}

/** A job the reply proposed for the card at the turn's end. Its result was written before the person answered,
 *  so it holds no job id: the saved job is the only one of that name made since the reply began. */
function ProposedJob({ name, since }: { name: string; since: number }) {
  const { t } = useI18n()
  const owner = useJobOwner()
  const tick = useStore($cronChangeTick)

  const { data } = useQuery({
    enabled: Boolean(owner),
    networkMode: 'always',
    placeholderData: keepPreviousData,
    queryFn: () => getCronJobsAs(owner!),
    queryKey: ['cron-proposed-jobs', owner?.connectionId ?? null, owner?.profile ?? null, tick],
    retry: false,
    staleTime: JOBS_STALE_MS
  })

  const saved = (data ?? []).filter(
    job => job.name === name && Date.parse(job.created_at ?? '') >= since * 1000 - CLOCK_SLACK_MS
  )

  return saved.length === 1 ? (
    <span className="flex items-center gap-1 text-(--ui-text-tertiary)">
      {t.assistant.approval.schedule.savedJob(name)}
      <OpenRoutineAction jobId={saved[0]!.id} />
    </span>
  ) : null
}

/** How far the clock of the machine that saved the job may be behind the one that stamped the reply. */
const CLOCK_SLACK_MS = 60_000

interface SavedJob {
  /** Empty while the job is only proposed. */
  jobId: string
  name: string
  /** Saved without a card, so the reply offers Undo. */
  undo: boolean
}

/** Every job a reply's cron calls created or proposed, direct or through the `tool_call` bridge (one result per
 *  call in a batch, else the single inner call's own output). Only a create's result has a `job_id` of its own. */
export function cronCreatedJobs(parts: readonly ToolCallLike[]): SavedJob[] {
  const found: SavedJob[] = []

  for (const part of parts) {
    if (part.type !== 'tool-call' || !part.toolName) {
      continue
    }

    const inner = part.toolName === 'tool_call' ? toolLabels(part.args as never).map(label => label.name) : [part.toolName]
    const output = resultRecord(part.result)
    const results = inner.length > 1 && Array.isArray(output?.results) ? output.results : [part.result]

    inner.forEach((name, index) => {
      const undoId = cronUndoJobId(name, results[index])
      const record = CRON_TOOLS.has(name) ? resultRecord(results[index]) : undefined
      const jobId = undoId ?? (record?.success === true ? jobIdOf(record.job_id) : undefined)

      const jobName = typeof record?.name === 'string' ? record.name : ''

      if (jobId || (jobName && record?.proposed === true)) {
        found.push({ jobId: jobId ?? '', name: jobName, undo: Boolean(undoId) })
      }
    })
  }

  return found
}

/** What a reply did to the routines, below its text: each job it created with a link to its page (redesign),
 *  and Undo for one saved without a card, without opening the turn's collapsed tool rows. */
export function CronUndoOnReply({ parts, since }: { parts: readonly ToolCallLike[]; since?: number }) {
  const { t } = useI18n()
  const portal = usePortalShell()
  const jobs = cronCreatedJobs(parts).filter(job => portal || job.undo)

  if (jobs.length === 0) {
    return null
  }

  return (
    <div className="flex flex-wrap items-center gap-2 px-(--message-text-indent) pt-1" data-slot="cron-undo-reply">
      {jobs.map((job, index) =>
        job.jobId ? (
          <span className="flex items-center gap-1 text-(--ui-text-tertiary)" key={job.jobId}>
            {job.name ? t.assistant.approval.schedule.savedJob(job.name) : null}
            {portal && <OpenRoutineAction jobId={job.jobId} />}
            {job.undo && <CronUndoAction jobId={job.jobId} />}
          </span>
        ) : since ? (
          <ProposedJob key={`${index}-${job.name}`} name={job.name} since={since} />
        ) : null
      )}
    </div>
  )
}
