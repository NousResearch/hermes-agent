'use client'

import { useStore } from '@nanostores/react'
import { type FC, memo, useMemo } from 'react'

import { useSessionView } from '@/app/chat/session-view'
import { SCAFFOLD_META_CLASS } from '@/components/chat/scaffold-row'
import { useI18n } from '@/i18n'
import { useStoresSelector } from '@/lib/use-session-slice'
import { $delegationOutcomesBySession, $settledSubagentsBySession, $subagentsBySession } from '@/store/subagents'

import {
  applyDelegationOutcomes,
  delegateProgress,
  type DelegateRow,
  delegateRowsFromCall,
  mergeDelegateRows,
  settledOutcomesForCall,
  withHelperRows
} from './delegate-model'
import type { ToolPart } from './fallback-model'
import { WorkTaskList, type WorkTaskRowModel, workTaskStatus } from './work-task'

const rowTasks = new WeakMap<DelegateRow, WorkTaskRowModel>()

/** The task-list view of a row; the same row gives the same object, so its task row can skip a render. */
export function taskOf(row: DelegateRow): WorkTaskRowModel {
  const known = rowTasks.get(row)

  if (known) {
    return known
  }

  const task: WorkTaskRowModel = {
    activity: row.activity,
    ...(row.durationSeconds !== undefined ? { durationSeconds: row.durationSeconds } : {}),
    goal: row.goal,
    ...(row.helper ? { helper: row.helper } : {}),
    id: row.id,
    ...(row.result ? { result: row.result } : {}),
    ...(row.sessionId ? { sessionId: row.sessionId } : {}),
    status: workTaskStatus(row.status),
    ...(row.step ? { step: row.step } : {}),
    ...(row.trace ? { trace: row.trace } : {})
  }

  rowTasks.set(row, task)

  return task
}

const DELEGATION_STORES = [$subagentsBySession, $settledSubagentsBySession, $delegationOutcomesBySession]

// One shared empty slice, so an absent session compares equal between reads.
const EMPTY: readonly never[] = []

const sliceOf = <T,>(map: Record<string, T[] | undefined>, sessionId: null | string): readonly T[] =>
  (sessionId ? map[sessionId] : undefined) ?? EMPTY

/**
 * One call's rows, live state included. Every child of the session publishes
 * through the same slices, so a write to one of them joins the rows again, but
 * the previous array comes back while this card's own rows are unchanged:
 * another call's progress costs a finished card a lookup, not a render.
 */
function useDelegateRows(args: unknown, result: unknown, toolCallId: string | undefined): readonly DelegateRow[] {
  const sessionId = useStore(useSessionView().$runtimeId)

  const read = useMemo(() => {
    const called = delegateRowsFromCall(args, result, toolCallId)
    let rows: readonly DelegateRow[] = []
    let seen: readonly (readonly unknown[])[] = []

    return () => {
      const live = sliceOf($subagentsBySession.get(), sessionId)
      // A finished child pruned from the live list at a turn boundary still settles its row.
      const settled = sliceOf($settledSubagentsBySession.get(), sessionId)
      // After a renderer reload: how this session's background tasks ended, by exact call + task.
      const outcomes = sliceOf($delegationOutcomesBySession.get(), sessionId)

      if (seen[0] === live && seen[1] === settled && seen[2] === outcomes) {
        return rows
      }

      seen = [live, settled, outcomes]

      const next = withHelperRows(
        applyDelegationOutcomes(
          mergeDelegateRows(called, [...live, ...settledOutcomesForCall(settled, called, toolCallId)], toolCallId),
          outcomes
        ),
        [...live, ...settled]
      )

      if (next.length !== rows.length || next.some((row, index) => row !== rows[index])) {
        rows = next
      }

      return rows
    }
  }, [args, result, sessionId, toolCallId])

  return useStoresSelector(DELEGATION_STORES, read)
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
    <div className={SCAFFOLD_META_CLASS} data-conversation-scaffold="" data-slot="delegate-progress">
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
  const rows = useDelegateRows(args, result, toolCallId)
  const tasks = useMemo(() => rows.map(taskOf), [rows])
  // The counts are this call's own tasks; a helper belongs to the agent that started it.
  const own = useMemo(() => rows.filter(row => !row.helper), [rows])

  if (tasks.length === 0) {
    return null
  }

  return (
    <div data-delegate-card="" data-slot="tool-block">
      {own.length > 1 && <DelegateProgressLine rows={own} />}
      <WorkTaskList tasks={tasks} />
    </div>
  )
})
