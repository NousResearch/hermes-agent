'use client'

import { useStore } from '@nanostores/react'
import { type FC, type ReactNode, useMemo, useState } from 'react'

import { useSessionView } from '@/app/chat/session-view'
import { useElapsedSeconds } from '@/components/chat/activity-timer'
import { ActivityTimerText } from '@/components/chat/activity-timer-text'
import { SCAFFOLD_GLYPH_CLASS, SCAFFOLD_LABEL_CLASS, SCAFFOLD_META_CLASS } from '@/components/chat/scaffold-row'
import { Codicon } from '@/components/ui/codicon'
import { FadeText } from '@/components/ui/fade-text'
import { useViewedInterval } from '@/hooks/use-viewed-interval'
import { useI18n } from '@/i18n'
import { AlertCircle, CheckCircle2, RefreshCw } from '@/lib/icons'
import { displayModelName } from '@/lib/model-status-label'
import { useSessionSlice } from '@/lib/use-session-slice'
import { cn } from '@/lib/utils'
import { $stoppedSubagentsBySession, $subagentsBySession } from '@/store/subagents'
import { openSessionInNewWindow } from '@/store/windows'

import {
  type DelegateRow,
  delegateRowsFromCall,
  type DelegateRowStatus,
  isDelegateRowLive,
  mergeDelegateRows,
  stopPendingText,
  stopReceiptDetail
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

  if (status === 'dispatched') {
    // Parked, not watched: the children outlived the turn that spawned them
    // and nothing in this transcript is streaming their progress. A spinner
    // here would claim a liveness we can't back up.
    return <span aria-hidden className="size-1.5 rounded-full bg-(--ui-text-tertiary)" />
  }

  return <CheckCircle2 aria-label={label} className="size-3.5 text-ds-success" />
}

/** The live clock only ticks while a stop is pending, so a settled card never re-renders on a timer. */
function StopPendingNote({ stopRequestedAt }: { stopRequestedAt: number }) {
  const { t } = useI18n()
  const [nowMs, setNowMs] = useState(Date.now)
  useViewedInterval(() => setNowMs(Date.now()), 1000, true)

  return (
    <p className={cn(SCAFFOLD_LABEL_CLASS, 'text-(--conversation-scaffold-meta)')} data-slot="delegate-stop-note">
      {stopPendingText(stopRequestedAt, nowMs, t.agents)}
    </p>
  )
}

/** After a stop: what the child's tool calls did, from their recorded outcomes. Never offers a replay. */
function stopSettledText(row: DelegateRow, agents: ReturnType<typeof useI18n>['t']['agents']): string[] {
  const receipt = row.stopReceipt

  if (!receipt) {
    return row.cleanupPending && !row.stopRequestedAt ? [agents.stopLeftRunning] : []
  }

  return [
    agents.stopReceipt(receipt.succeeded, receipt.failed, receipt.skipped, receipt.unknown),
    ...stopReceiptDetail(receipt, agents),
    ...(receipt.omitted ? [agents.stopCallsOmitted(receipt.omitted, receipt.calls.length)] : [])
  ]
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
  const elapsed = useElapsedSeconds(live, `delegate:${row.id}`)
  const activity = row.activity.slice(-TICKER_DEPTH)
  const settledStop = live ? [] : stopSettledText(row, t.agents)

  const statusLabel = live
    ? copy.statusRunning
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
      {settledStop.length > 0 ? (
        <div className="min-w-0 max-w-full pl-5" data-slot="delegate-stop-receipt">
          {settledStop.map(line => (
            <p
              className={cn(SCAFFOLD_LABEL_CLASS, 'text-(--conversation-scaffold-meta)')}
              data-selectable-text="true"
              key={line}
            >
              {line}
            </p>
          ))}
          {open ? (
            <button
              className={cn(
                SCAFFOLD_LABEL_CLASS,
                'text-left underline-offset-2 hover:text-foreground hover:underline focus-visible:text-foreground'
              )}
              data-slot="delegate-stop-evidence"
              onClick={open}
              type="button"
            >
              {t.agents.stopReceiptEvidence}
            </button>
          ) : null}
        </div>
      ) : null}
      {row.stopRequestedAt && (live || row.cleanupPending) ? (
        <div className="min-w-0 max-w-full pl-5">
          <StopPendingNote stopRequestedAt={row.stopRequestedAt} />
        </div>
      ) : null}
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
  // A stopped child a later turn pruned still owns its receipt here; the live roster is joined first.
  const stopped = useSessionSlice($stoppedSubagentsBySession, sessionId)

  const rows = useMemo(
    () =>
      mergeDelegateRows(
        delegateRowsFromCall(args, result, toolCallId),
        stopped.length ? [...live, ...stopped] : live,
        toolCallId
      ),
    [args, live, result, stopped, toolCallId]
  )

  if (rows.length === 0) {
    return null
  }

  return (
    <div className="grid grid-cols-1 min-w-0 gap-(--tool-row-gap)" data-delegate-card="" data-slot="tool-block">
      {rows.map(row => (
        <DelegateRowView key={row.id} row={row} />
      ))}
    </div>
  )
}
