import { useStore } from '@nanostores/react'
import { type QueryClient, useMutation, useMutationState, useQuery, useQueryClient } from '@tanstack/react-query'

import type { ResolvedOwner } from '@/api/client'
import { deleteCronJob, getCronJobAs, getCronJobsAs, isCronJobGone } from '@/api/cron'
import { useComposerScope } from '@/app/chat/composer/scope'
import { useSessionView } from '@/app/chat/session-view'
import { useChatOwnerLookup } from '@/app/chat/use-chat-owner-lookup'
import { Button } from '@/components/ui/button'
import { useI18n } from '@/i18n'
import { toolLabels } from '@/lib/connector-tools'
import { $primaryGatewayRoute } from '@/store/gateway-primary-route'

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

/** The job a cron create saved without a card, from its structured `saved_without_card` field (`undo` in
 *  transcripts before it was renamed; tools/cronjob_tools.py);
 *  undefined for anything else, including the same words quoted in a list or a prompt. */
export function cronUndoJobId(toolName: string, result: unknown): string | undefined {
  const record = CRON_TOOLS.has(toolName) ? resultRecord(result) : undefined
  const undo = record?.success === true ? resultRecord(record.saved_without_card ?? record.undo) : undefined
  const jobId = undo?.job_id

  return typeof jobId === 'string' && JOB_ID.test(jobId) ? jobId : undefined
}

/** A chat and its owner, in every cache key: chat and job ids survive copying a profile to another machine. */
type ChatKey = readonly (null | string)[]

/** "Undo" beside a job Hermes saved without a card: removes that job through the job-remove path
 *  (`DELETE /api/cron/jobs/<id>`) on the gateway and profile that own this row's chat. The owner is the one
 *  the chat's surface publishes, which follows the opened route, so a copy of the chat on another machine
 *  (same chat and job ids) is never mistaken for it. */
export function CronUndoAction({ jobId }: { jobId: string }) {
  const storedId = useStore(useSessionView().$storedId)
  const { connectionId, profile, profileOnly } = useComposerScope()

  if (!profile) {
    return <LookedUpUndo jobId={jobId} storedId={storedId} />
  }

  return (
    <OwnedUndo
      jobId={jobId}
      owner={{ connectionId: profileOnly ? null : connectionId || null, profile }}
      shownOn={connectionId || null}
      storedId={storedId}
    />
  )
}

/** Undo in a chat whose surface names no owner: an archived chat or a delegate child opened by id. */
function LookedUpUndo({ jobId, storedId }: { jobId: string; storedId: null | string }) {
  const { data, isFetching, refetch } = useChatOwnerLookup(storedId)
  const primary = useStore($primaryGatewayRoute).connectionId

  return (
    <OwnedUndo
      jobId={jobId}
      lookingUp={isFetching}
      onUnowned={() => void refetch()}
      owner={data ?? null}
      shownOn={data?.connectionId ?? primary}
      storedId={storedId}
    />
  )
}

interface OwnedUndoProps {
  jobId: string
  lookingUp?: boolean
  /** A click found no owner: look again, so the next click can work. */
  onUnowned?: () => void
  owner: null | ResolvedOwner
  /** The connection shown for the owner. Part of a profile-only owner's identity: it moves with the primary. */
  shownOn: null | string
  storedId: null | string
}

/** The click lives in the mutation cache, not the row: a chat closed and reopened mid-delete, or after
 *  it, still shows what happened. After a restart the owner's job store answers instead. */
function OwnedUndo({ jobId, lookingUp = false, onUnowned, owner, shownOn, storedId }: OwnedUndoProps) {
  const { t } = useI18n()
  const chat: ChatKey = [owner?.connectionId ?? null, owner?.profile ?? null, shownOn, storedId]
  const copy = t.assistant.approval.schedule
  const queryClient = useQueryClient()
  const mutationKey = ['cron-undo', ...chat, jobId]
  const clicks = useMutationState({ filters: { exact: true, mutationKey }, select: click => click.state.status })
  const last = clicks.at(-1)

  // networkMode: a gateway on this machine answers while the computer is offline.
  const undo = useMutation({
    gcTime: Infinity,
    mutationFn: () => removeForOwner(owner, storedId, jobId),
    mutationKey,
    networkMode: 'always'
  })

  const gone = useQuery({
    enabled: Boolean(storedId && owner) && last !== 'pending' && last !== 'success',
    networkMode: 'always',
    queryFn: () => jobIsGone(queryClient, owner!, chat, jobId),
    queryKey: ['cron-undo-gone', ...chat, jobId],
    retry: false,
    // A removed job's id never comes back.
    staleTime: query => (query.state.data ? Infinity : JOBS_STALE_MS)
  })

  // Absence alone doesn't mean the user clicked Undo: completed reminders age out too.
  if (gone.data && !last) {
    return null
  }

  if (last === 'success') {
    return <span className="shrink-0 text-(--ui-text-tertiary)" data-slot="cron-undo-done">{copy.undone}</span>
  }

  return (
    <Button
      className="h-5 shrink-0 rounded-md px-1.5 text-[length:calc(0.7rem*var(--conversation-meta-scale,1))]"
      data-slot="cron-undo"
      disabled={lookingUp || last === 'pending'}
      onClick={event => {
        event.stopPropagation()

        if (!queryClient.isMutating({ exact: true, mutationKey })) {
          undo.mutate()
        }

        if (!owner) {
          onUnowned?.()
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

/** Every job a reply's cron calls saved without a card, direct or through the `tool_call` bridge (one
 *  result per call in a batch, else the single inner call's own output), as `{ jobId, name }`. */
export function cronUndoJobs(parts: readonly ToolCallLike[]): { jobId: string; name: string }[] {
  const found: { jobId: string; name: string }[] = []

  for (const part of parts) {
    if (part.type !== 'tool-call' || !part.toolName) {
      continue
    }

    const inner = part.toolName === 'tool_call' ? toolLabels(part.args as never).map(label => label.name) : [part.toolName]
    const output = resultRecord(part.result)
    const results = inner.length > 1 && Array.isArray(output?.results) ? output.results : [part.result]

    inner.forEach((name, index) => {
      const jobId = cronUndoJobId(name, results[index])
      const record = resultRecord(results[index])

      if (jobId) {
        found.push({ jobId, name: typeof record?.name === 'string' ? record.name : '' })
      }
    })
  }

  return found
}

/** The Undo controls on the reply itself, below its text: a job Hermes saved without a card can be
 *  undone without opening the turn's collapsed tool rows. */
export function CronUndoOnReply({ parts }: { parts: readonly ToolCallLike[] }) {
  const { t } = useI18n()
  const jobs = cronUndoJobs(parts)

  if (jobs.length === 0) {
    return null
  }

  return (
    <div className="flex flex-wrap items-center gap-2 px-(--message-text-indent) pt-1" data-slot="cron-undo-reply">
      {jobs.map(job => (
        <span className="flex items-center gap-1 text-(--ui-text-tertiary)" key={job.jobId}>
          {job.name ? t.assistant.approval.schedule.savedJob(job.name) : null}
          <CronUndoAction jobId={job.jobId} />
        </span>
      ))}
    </div>
  )
}
