'use client'

import { useStore } from '@nanostores/react'
import { type FC, memo, useCallback, useMemo } from 'react'

import { useSessionView } from '@/app/chat/session-view'
import { $overviewPaneVisible, showOverviewPane, toggleOverviewPane } from '@/app/redesign/developer-tool-panel'
import { SCAFFOLD_LABEL_CLASS, SCAFFOLD_META_CLASS, ScaffoldRow } from '@/components/chat/scaffold-row'
import { useI18n } from '@/i18n'
import { useStoresSelector } from '@/lib/use-session-slice'
import { TILE_PANE_PREFIX } from '@/store/session-focus'
import { $portalShell } from '@/store/shell-variant'
import { $shownDelegation, delegationDisclosureId } from '@/store/shown-delegation'
import { $delegationOutcomesBySession, $settledSubagentsBySession, $subagentsBySession } from '@/store/subagents'
import { $toolDisclosureOpen, setToolDisclosureOpen } from '@/store/tool-view'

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
    ...(row.steerable ? { steerable: true } : {}),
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
 * Beside a multi-task card's title: how many of the call's children have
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
    <span className={SCAFFOLD_META_CLASS} data-slot="delegate-progress">
      {parts.join(' · ')}
    </span>
  )
}

type DelegateCall = Pick<ToolPart, 'args' | 'result' | 'toolCallId'>

/** How many subagents a call started and how far they are. The counts are the call's own tasks; a helper
 *  belongs to the agent that started it. */
function DelegateTitle({ rows }: { rows: readonly DelegateRow[] }) {
  const { t } = useI18n()
  const own = useMemo(() => rows.filter(row => !row.helper), [rows])

  return (
    <span className="flex min-w-0 items-baseline gap-2">
      <span className={SCAFFOLD_LABEL_CLASS}>{t.statusStack.subagents(own.length)}</span>
      {own.length > 1 && <DelegateProgressLine rows={own} />}
    </span>
  )
}

/** A call's title over its list of subagents. The title folds the list away and back, and remembers which. */
export const DelegateCard: FC<DelegateCall & { defaultOpen?: boolean }> = memo(function DelegateCard({
  args,
  defaultOpen = true,
  result,
  toolCallId
}) {
  const rows = useDelegateRows(args, result, toolCallId)
  const tasks = useMemo(() => rows.map(taskOf), [rows])
  const disclosureId = delegationDisclosureId(toolCallId)
  const working = rows.some(row => row.status === 'running' || row.status === 'queued')
  const open = useStore($toolDisclosureOpen(disclosureId)) ?? (defaultOpen || working)
  const toggle = useCallback(() => setToolDisclosureOpen(disclosureId, !open), [disclosureId, open])

  if (tasks.length === 0) {
    return null
  }

  return (
    <div data-delegate-card="" data-slot="tool-block">
      <div data-conversation-scaffold="" data-slot="delegate-card-title">
        <ScaffoldRow onToggle={toggle} open={open}>
          <DelegateTitle rows={rows} />
        </ScaffoldRow>
      </div>
      {open && <WorkTaskList tasks={tasks} />}
    </div>
  )
})

/** The chat's one line for a call: it shows the call's list in the side panel, and puts the panel away again. */
function DelegateLine({ args, result, toolCallId = '' }: DelegateCall) {
  const view = useSessionView()
  const rows = useDelegateRows(args, result, toolCallId)
  const panelOpen = useStore($overviewPaneVisible)
  const shown = useStore($shownDelegation)?.toolCallId === toolCallId && panelOpen

  const show = useCallback(() => {
    const paneId = view.kind === 'tile' ? `${TILE_PANE_PREFIX}${view.$storedId.get() ?? ''}` : 'workspace'

    if (shown) {
      toggleOverviewPane(paneId)

      return
    }

    setToolDisclosureOpen(delegationDisclosureId(toolCallId), true)
    $shownDelegation.set({ toolCallId })
    showOverviewPane(paneId)
  }, [shown, toolCallId, view])

  if (rows.length === 0) {
    return null
  }

  return (
    <div data-conversation-scaffold="" data-delegate-card="" data-slot="tool-block">
      <ScaffoldRow onToggle={show} open={shown}>
        <DelegateTitle rows={rows} />
      </ScaffoldRow>
    </div>
  )
}

/**
 * A `delegate_task` call, as the fan-out it is.
 *
 * The generic tool row can only say "Delegated 2 tasks" and hand over a blob
 * of JSON — the work itself happens in child sessions the transcript never
 * sees. The chat keeps one line with the counts; the side panel's Overview
 * lists the children by the goals the user gave (app/redesign/overview-subagents.tsx).
 * Classic has no Overview, so there the list stays under its title.
 *
 * A background fan-out keeps its line for good. Subagents the turn waited for
 * end up in the turn's work summary instead, as "2 tasks complete".
 */
export const DelegateTool: FC<DelegateCall> = memo(function DelegateTool(call) {
  return useStore($portalShell) ? <DelegateLine {...call} /> : <DelegateCard {...call} />
})
