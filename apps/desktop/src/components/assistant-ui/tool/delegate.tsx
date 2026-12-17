'use client'

import { useStore } from '@nanostores/react'
import { type FC, type ReactNode, useMemo } from 'react'

import { useSessionView } from '@/app/chat/session-view'
import { useElapsedSeconds } from '@/components/chat/activity-timer'
import { ActivityTimerText } from '@/components/chat/activity-timer-text'
import { SCAFFOLD_GLYPH_CLASS, SCAFFOLD_LABEL_CLASS, SCAFFOLD_META_CLASS } from '@/components/chat/scaffold-row'
import { Codicon } from '@/components/ui/codicon'
import { FadeText } from '@/components/ui/fade-text'
import { useI18n } from '@/i18n'
import { AlertCircle, CheckCircle2, RefreshCw } from '@/lib/icons'
import { displayModelName } from '@/lib/model-status-label'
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

// Activity lines kept mounted behind the visible one. Enough for the reel to
// read as motion, few enough that a chatty child doesn't hold a hundred rows
// in the DOM per subagent.
const TICKER_DEPTH = 6

function statusGlyph(status: DelegateRowStatus, label: string): ReactNode {
  if (isDelegateRowLive(status)) {
    // A running child already reports itself through its ticking activity line
    // and elapsed timer. A looping glyph here would be a second animation in a
    // row whose whole point is to sit quietly beside the command that is
    // actually running (HADESK-597), so the live mark is static.
    return <RefreshCw aria-label={label} className="size-3.5 text-(--ui-text-tertiary)" />
  }

  if (status === 'failed' || status === 'interrupted') {
    return <AlertCircle aria-label={label} className="size-3.5 text-destructive" />
  }

  if (status === 'queued') {
    // Waiting for a slot in its call's running window: not started, so no live
    // mark and no timer, only the parked dot with a name a reader can hear.
    return <span aria-label={label} className="size-1.5 rounded-full bg-(--ui-text-tertiary)" role="img" />
  }

  if (status === 'dispatched') {
    // Parked, not watched: the children outlived the turn that spawned them
    // and nothing in this transcript is streaming their progress. A spinner
    // here would claim a liveness we can't back up.
    return <span aria-hidden className="size-1.5 rounded-full bg-(--ui-text-tertiary)" />
  }

  return <CheckCircle2 aria-label={label} className="size-3.5 text-ds-success" />
}

/**
 * One delegated child: who it is on the first line, what it is doing on the
 * second.
 *
 * The title carries the goal and the model running it — the two things that
 * identify a child you didn't dispatch yourself — with the elapsed time
 * trailing while it works. Underneath, a single ticking line of its relayed
 * activity, so a fan-out of five children costs ten lines of transcript
 * whatever they get up to.
 */
function DelegateRowView({ row }: { row: DelegateRow }) {
  const parentSessionId = useStore(useSessionView().$storedId)
  const { t } = useI18n()
  const copy = t.assistant.tool
  const { sessionId } = row
  const live = isDelegateRowLive(row.status)
  // Keyed only once running: the keyed origin is fixed on first read, so a
  // queued row must not claim it or the timer would count its queue wait.
  const elapsed = useElapsedSeconds(live, live ? `delegate:${row.id}` : undefined)
  const activity = row.activity.slice(-TICKER_DEPTH)

  const statusLabel = live
    ? copy.statusRunning
    : row.status === 'queued'
      ? t.agents.queued
      : row.status === 'failed' || row.status === 'interrupted'
        ? copy.statusError
        : copy.statusDone

  const meta = [
    row.model ? displayModelName(row.model) : '',
    !live && row.durationSeconds ? formatDurationSeconds(row.durationSeconds) : ''
  ].filter(Boolean)

  // Only a child that reported its own session id has somewhere to go.
  const open = sessionId ? () => void openSessionInNewWindow(sessionId, { watch: true, parentSessionId }) : undefined

  // The scaffold mark goes on the goal row, NEVER on this wrapper: it fades to
  // 0.67, and opacity opens a stacking context around the ticker's transformed
  // reel, which is how old activity lines painted through the one-line window
  // and the whole card read as stacked ghosts (#105579). styles.css's own
  // invariant: the mark is per surface and never on a container.
  return (
    <div className="grid grid-cols-1 min-w-0 max-w-full gap-0.5 rounded-xl border border-(--ui-stroke-tertiary) px-3 py-2">
      <div className="flex min-w-0 max-w-full items-center gap-1.5" data-conversation-scaffold="">
        <span className={SCAFFOLD_GLYPH_CLASS}>{statusGlyph(row.status, statusLabel)}</span>
        <button
          className={cn(
            SCAFFOLD_LABEL_CLASS,
            'min-w-0 truncate text-left transition-colors',
            open ? 'hover:text-foreground focus-visible:text-foreground' : 'cursor-default'
          )}
          disabled={!open}
          onClick={open}
          type="button"
        >
          {row.goal}
        </button>
        {meta.length > 0 && <span className={SCAFFOLD_META_CLASS}>{meta.join(' · ')}</span>}
        {live && <ActivityTimerText className={cn(SCAFFOLD_META_CLASS, 'ml-auto')} seconds={elapsed} />}
        <Codicon className="ml-auto shrink-0 text-(--conversation-scaffold-text)" name="agent" size="0.625rem" />
      </div>
      {activity.length > 0 && (
        <div className="min-w-0 max-w-full pl-5">
          <ToolRunTicker>
            {activity.map((text, index) => (
              <FadeText
                className={cn(SCAFFOLD_LABEL_CLASS, 'text-(--conversation-scaffold-meta)')}
                key={`${row.id}:${index}`}
              >
                {text}
              </FadeText>
            ))}
          </ToolRunTicker>
        </div>
      )}
    </div>
  )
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
 * sees. This lists those children instead, joining what the call dispatched to
 * what the subagent store knows about them, so a delegation reads like the
 * several agents it actually is.
 *
 * A card, never folded into a run summary: the point of the block is the live
 * list, and a ticker cycling one line across five children would show four of
 * them nothing.
 */
export const DelegateTool: FC<Pick<ToolPart, 'args' | 'result' | 'toolCallId'>> = ({ args, result, toolCallId }) => {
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

  if (rows.length === 0) {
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
}
