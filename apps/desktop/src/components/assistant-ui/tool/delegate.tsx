'use client'

import { useStore } from '@nanostores/react'
import { type FC, memo, useMemo } from 'react'

import { useSessionView } from '@/app/chat/session-view'
import { useSessionSlice } from '@/lib/use-session-slice'
import { cn } from '@/lib/utils'
import { $delegationOutcomesBySession, $settledSubagentsBySession, $subagentsBySession } from '@/store/subagents'
import { openSessionInNewWindow } from '@/store/windows'

import {
  applyDelegationOutcomes,
  delegateProgress,
  type DelegateRow,
  delegateRowsFromCall,
  type DelegateRowStatus,
  isDelegateRowLive,
  mergeDelegateRows,
  settledOutcomesForCall
} from './delegate-model'
import { formatDurationSeconds, type ToolPart } from './fallback-model'
import { ToolRunTicker } from './run-ticker'

function taskOf(row: {
  activity: string[]
  durationSeconds?: number
  goal: string
  id: string
  sessionId?: string
  status: DelegateRowStatus
}): WorkTaskRowModel {
  return {
    activity: row.activity,
    ...(row.durationSeconds !== undefined ? { durationSeconds: row.durationSeconds } : {}),
    goal: row.goal,
    id: row.id,
    ...(row.sessionId ? { sessionId: row.sessionId } : {}),
    status: workTaskStatus(row.status)
  }
}

/**
 * One line over a multi-task card: how many of the call's children have
 * settled, how many run, how many still wait. A 40-file fan-out run a few at a
 * time is a long list; this is the part you read without scrolling it.
 */
function DelegateProgressLine({ rows }: { rows: readonly DelegateRow[] }) {
  const { t } = useI18n()
  const copy = t.assistant.tool
  const { cancelled, done, running, total, waiting } = delegateProgress(rows)

  const parts = [
    copy.delegateDone(done, total),
    running > 0 ? copy.delegateRunning(running) : '',
    waiting > 0 ? copy.delegateWaiting(waiting) : '',
    cancelled > 0 ? copy.delegateCancelled(cancelled) : ''
  ].filter(Boolean)

  return (
    <div className={cn(SCAFFOLD_META_CLASS, 'px-1')} data-conversation-scaffold="" data-slot="delegate-progress">
      {parts.join(' · ')}
    </div>
  )
}

/**
 * A `delegate_task` call, as the fan-out it is.
 *
 * The generic tool row can only say "Delegated 2 tasks" and hand over a blob
 * of JSON — the work itself happens in child sessions the transcript never
 * sees. This lists those children by the goals the user gave, each with its
 * own status in words and its activity folded underneath.
 *
 * The same list is what a settled turn's work summary shows: a running fan-out
 * stays open, and once every child finishes the summary folds the list into
 * "2 tasks complete".
 */
export const DelegateTool: FC<Pick<ToolPart, 'args' | 'result' | 'toolCallId'>> = memo(function DelegateTool({
  args,
  result,
  toolCallId
}) {
  const sessionId = useStore(useSessionView().$runtimeId)
  const live = useSessionSlice($subagentsBySession, sessionId)
  // A finished child pruned from the live list at a turn boundary still settles its row.
  const settled = useSessionSlice($settledSubagentsBySession, sessionId)
  // After a renderer reload: how this session's background tasks ended, by exact call + task.
  const outcomes = useSessionSlice($delegationOutcomesBySession, sessionId)

  const rows = useMemo(() => {
    const called = delegateRowsFromCall(args, result, toolCallId)

    const merged = mergeDelegateRows(
      called,
      [...live, ...settledOutcomesForCall(settled, called, toolCallId)],
      toolCallId
    )

    return applyDelegationOutcomes(merged, outcomes)
  }, [args, live, outcomes, result, settled, toolCallId])

  if (tasks.length === 0) {
    return null
  }

  return (
    <div className="grid grid-cols-1 min-w-0 gap-(--tool-row-gap)" data-delegate-card="" data-slot="tool-block">
      {rows.length > 1 && <DelegateProgressLine rows={rows} />}
      {rows.map(row => (
        <DelegateRowView key={row.id} row={row} />
      ))}
    </div>
  )
})
