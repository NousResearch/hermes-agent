import { useStore } from '@nanostores/react'
import { useState } from 'react'

import { deleteCronJob } from '@/api/cron'
import { useSessionView } from '@/app/chat/session-view'
import { Button } from '@/components/ui/button'
import { useI18n } from '@/i18n'
import { connectionOwnerFor } from '@/store/connection-request'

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

/** The job a cron create saved without a card, from its structured `undo` field (tools/cronjob_tools.py);
 *  undefined for anything else, including the same words quoted in a list or a prompt. */
export function cronUndoJobId(toolName: string, result: unknown): string | undefined {
  const record = CRON_TOOLS.has(toolName) ? resultRecord(result) : undefined
  const undo = record?.success === true ? resultRecord(record.undo) : undefined
  const jobId = undo?.job_id

  return typeof jobId === 'string' && JOB_ID.test(jobId) ? jobId : undefined
}

type UndoState = 'failed' | 'idle' | 'removed' | 'removing'

/** "Undo" beside a job Hermes saved without a card: removes that job through the job-remove path
 *  (`DELETE /api/cron/jobs/<id>`) on the gateway and profile that own this row's session, which can
 *  differ from the window's foreground connection in a session tile. */
export function CronUndoAction({ jobId }: { jobId: string }) {
  const { t } = useI18n()
  const storedId = useStore(useSessionView().$storedId)
  const copy = t.assistant.approval.schedule
  const [state, setState] = useState<UndoState>('idle')

  if (state === 'removed') {
    return <span className="shrink-0 text-(--ui-text-tertiary)" data-slot="cron-undo-done">{copy.undone}</span>
  }

  return (
    <Button
      className="h-5 shrink-0 rounded-md px-1.5 text-[length:calc(0.7rem*var(--conversation-meta-scale,1))]"
      data-slot="cron-undo"
      disabled={state === 'removing'}
      onClick={event => {
        event.stopPropagation()
        setState('removing')
        void removeForOwner(storedId, jobId).then(setState)
      }}
      size="sm"
      type="button"
      variant="ghost"
    >
      {state === 'failed' ? copy.undoFailed : copy.undo}
    </Button>
  )
}

async function removeForOwner(sessionId: null | string, jobId: string): Promise<UndoState> {
  const owner = sessionId ? await connectionOwnerFor(sessionId, 'cron.remove') : null

  if (!owner) {
    return 'failed'
  }

  try {
    const result = await deleteCronJob(jobId, { connectionId: owner.connectionId, profile: owner.profile })

    return result.ok ? 'removed' : 'failed'
  } catch {
    return 'failed'
  }
}

/** The Undo control for a settled cron tool row, or nothing when the row saved no job unasked. */
export function CronUndoSlot({ pending, result, toolName }: { pending: boolean; result: unknown; toolName: string }) {
  const jobId = pending ? undefined : cronUndoJobId(toolName, result)

  return jobId ? <CronUndoAction jobId={jobId} /> : null
}
