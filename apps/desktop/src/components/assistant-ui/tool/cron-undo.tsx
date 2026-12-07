import { useState } from 'react'

import { deleteCronJob } from '@/api/cron'
import { Button } from '@/components/ui/button'
import { useI18n } from '@/i18n'

// The confirmation line a job saved without a card carries (tools/cronjob_consent.py::undo_line).
// Matched in the raw result, so a call made through the tool_call bridge finds it too.
const UNDO_LINE = /Undo: \/cron remove ([0-9a-f]{6,32})\b/

const CRON_TOOLS: ReadonlySet<string> = new Set(['cronjob', 'cronjob_manage', 'tool_call'])

/** The job id a cron tool result offers to undo, or undefined when it saved nothing unasked. */
export function cronUndoJobId(toolName: string, result: unknown): string | undefined {
  if (!CRON_TOOLS.has(toolName) || result == null) {
    return undefined
  }

  const text = typeof result === 'string' ? result : JSON.stringify(result)

  return UNDO_LINE.exec(text)?.[1]
}

type UndoState = 'failed' | 'idle' | 'removed' | 'removing'

/** "Undo" beside a job Hermes saved without a card: removes that job through the job-remove path
 *  (`DELETE /api/cron/jobs/<id>`, scoped to this window's profile). */
export function CronUndoAction({ jobId }: { jobId: string }) {
  const { t } = useI18n()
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
        deleteCronJob(jobId).then(
          result => setState(result.ok ? 'removed' : 'failed'),
          () => setState('failed')
        )
      }}
      size="sm"
      type="button"
      variant="ghost"
    >
      {state === 'failed' ? copy.undoFailed : copy.undo}
    </Button>
  )
}

/** The Undo control for a settled cron tool row, or nothing when the row saved no job unasked. */
export function CronUndoSlot({ pending, result, toolName }: { pending: boolean; result: unknown; toolName: string }) {
  const jobId = pending ? undefined : cronUndoJobId(toolName, result)

  return jobId ? <CronUndoAction jobId={jobId} /> : null
}
