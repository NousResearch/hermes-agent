'use client'

import { useStore } from '@nanostores/react'
import { type FC, memo, useMemo } from 'react'

import { useSessionView } from '@/app/chat/session-view'
import { useSessionSlice } from '@/lib/use-session-slice'
import { $subagentsBySession } from '@/store/subagents'

import { delegateRowsFromCall, type DelegateRowStatus, mergeDelegateRows } from './delegate-model'
import type { ToolPart } from './fallback-model'
import { WorkTaskList, type WorkTaskRowModel, workTaskStatus } from './work-task'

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

  const tasks = useMemo(
    () =>
      mergeDelegateRows(delegateRowsFromCall(args, result, toolCallId), live, toolCallId).map(taskOf),
    [args, live, result, toolCallId]
  )

  if (tasks.length === 0) {
    return null
  }

  return (
    <div data-delegate-card="" data-slot="tool-block">
      <WorkTaskList tasks={tasks} />
    </div>
  )
})
