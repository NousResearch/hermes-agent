import { useAui, useAuiState } from '@assistant-ui/react'
import { createContext, memo, type ReactNode, use, useCallback, useEffect, useRef, useState } from 'react'

import {
  ACTIVITY_STAGE_META,
  type ActivityFilter,
  summarizeTurnActivity,
  type TurnActivityOverview
} from '@/components/assistant-ui/tool/activity-stages'
import type { ToolCallLike } from '@/components/assistant-ui/tool/run-summary'
import { ranOnUserDevice, UserDeviceMark } from '@/components/assistant-ui/tool/user-device-badge'
import { Codicon } from '@/components/ui/codicon'
import { ToolIcon } from '@/components/ui/tool-icon'
import { Tip } from '@/components/ui/tooltip'
import { useI18n } from '@/i18n'
import { isSilentTool, isVisibleWhenWorkFolded } from '@/lib/tool-render-class'
import { cn } from '@/lib/utils'

/**
 * A finished turn's work folds into one line.
 *
 * While the agent works, every thought and tool call is its own one-line row,
 * with whatever it said between them. Once the turn settles, all of that folds
 * into a single "Worked for 1m 3s" line above the answer; opening it brings the
 * rows back, and each row still opens onto its command and output.
 *
 * "Work" is everything up to the turn's last thought or tool call, across every
 * bubble the turn spans (the live view spreads one turn over several bubbles,
 * history folds it into one, and both have to agree). The prose after that is
 * the answer and stays put. A thought or call that lands after the answer (a
 * late reasoning or tool event) folds too, but never takes the answer with it,
 * whether it arrives in a bubble of its own or history appends it to the
 * answer's bubble.
 */

/** One message of a response, as the fold needs it. */
export interface TurnWorkRow {
  id: string
  /** Index of the message's last reasoning or drawn tool-call part; -1 when it holds none. */
  lastWorkIndex: number
  /** Index of the message's last non-empty text part; -1 when it holds none. */
  lastTextIndex: number
  /** Index of the last reasoning or drawn tool-call part before that text; -1 when there is none. */
  lastWorkBeforeTextIndex: number
  /** Tool calls the fold hides: silent tools such as `todo` draw no row, and an image or a consent
   *  card stays outside the fold, so neither is work it can fold away. */
  tools: number
  /** Compact stage breakdown for the folded tool calls so the summary line can show what happened. */
  toolCalls?: readonly ToolCallLike[]
  /** Contiguous non-empty reasoning blocks folded with the work. */
  thoughts: number
  /** A call acted on the user's computer: the folded line says so, like the row it hides. */
  userDevice: boolean
  /** Unix seconds: earliest part start, latest part end, and the measured turn length. */
  startedAt?: number
  completedAt?: number
  durationS?: number
}

/** Every part of a message that lies wholly before the turn's last piece of work. */
export const ALL_PARTS = Number.MAX_SAFE_INTEGER

export interface TurnWorkFold {
  /** Per message id: parts at or below this index are work, the rest are the answer. */
  cutoffs: Readonly<Record<string, number>>
  /** Per answer message id holding late work after its text: parts past this index (the answer text) fold too. */
  lateAfter: Readonly<Record<string, number>>
  durationS?: number
  overview?: TurnActivityOverview
  userDevice: boolean
}

/**
 * Where a response's work ends. A turn that called no tools has nothing to fold:
 * its thinking is already a single line, and folding that would only hide it.
 *
 * `promptAt` is when the user sent the turn's prompt: the work runs from there
 * to the last thing the response did, which is what "Worked for" reports when
 * the turn was not timed live (a reloaded chat).
 */
export function turnWorkFold(rows: readonly TurnWorkRow[], promptAt?: number): null | TurnWorkFold {
  // The answer is the turn's last text, and the work ends at the last thought or
  // call before it. Measured from the last thought or call of all, a late
  // reasoning or tool event landing after the answer folded the answer away.
  const answer = rows.findLastIndex(row => row.lastTextIndex >= 0)
  const answerRow = answer >= 0 ? rows[answer] : undefined
  let boundary: number
  let boundaryCut: number

  if (answerRow && answerRow.lastWorkBeforeTextIndex >= 0) {
    boundary = answer
    boundaryCut = answerRow.lastWorkBeforeTextIndex
  } else {
    boundary = rows.slice(0, answer >= 0 ? answer : rows.length).findLastIndex(row => row.lastWorkIndex >= 0)
    boundaryCut = boundary >= 0 ? rows[boundary]!.lastWorkIndex : -1
  }

  // A bubble of work after the answer bubble (a late thought or call) folds whole.
  const isLateWork = (row: TurnWorkRow, index: number) => answer >= 0 && index > answer && row.lastWorkIndex >= 0
  // History appends a settled late call to the answer's own bubble: what follows its text folds.
  const lateAfter: Record<string, number> =
    answerRow && answerRow.lastWorkIndex > answerRow.lastTextIndex ? { [answerRow.id]: answerRow.lastTextIndex } : {}

  // Late work is foldable even when nothing came before the answer (a text-only
  // answer followed by the turn's first call, in its own bubble or the answer's).
  const lateWork = rows.some(isLateWork) || Object.keys(lateAfter).length > 0

  if ((boundary < 0 && !lateWork) || !rows.some(row => row.tools > 0)) {
    return null
  }

  const cutoffs: Record<string, number> = {}
  let startedAt = promptAt
  let completedAt: number | undefined
  let durationS: number | undefined

  const allTools: ToolCallLike[] = []
  let thoughtCount = 0

  rows.forEach((row, index) => {
    const lateWork = isLateWork(row, index)

    cutoffs[row.id] = index < boundary || lateWork ? ALL_PARTS : index === boundary ? boundaryCut : -1

    if (row.toolCalls?.length) {
      allTools.push(...row.toolCalls)
    }

    thoughtCount += row.thoughts

    if (row.startedAt !== undefined) {
      startedAt = startedAt === undefined ? row.startedAt : Math.min(startedAt, row.startedAt)
    }

    if (row.completedAt !== undefined) {
      completedAt = completedAt === undefined ? row.completedAt : Math.max(completedAt, row.completedAt)
    }

    durationS = row.durationS ?? durationS
  })

  if (durationS === undefined && startedAt !== undefined && completedAt !== undefined && completedAt > startedAt) {
    durationS = completedAt - startedAt
  }

  const overview = allTools.length > 0 ? summarizeTurnActivity(allTools, thoughtCount) : undefined

  return {
    cutoffs,
    lateAfter,
    ...(overview ? { overview } : {}),
    userDevice: rows.some(row => row.userDevice),
    ...(durationS !== undefined ? { durationS: Math.round(durationS) } : {})
  }
}

interface WorkPart {
  args?: unknown
  completedAt?: number
  isError?: boolean
  result?: unknown
  text?: unknown
  timestamp?: number
  toolCallId?: string
  toolName?: string
  type: string
}

interface WorkMessageTimes {
  durationS?: unknown
  timelineCompletedAt?: unknown
  timelineTimestamp?: unknown
}

export const finiteSeconds = (value: unknown): number | undefined =>
  typeof value === 'number' && Number.isFinite(value) && value > 0 ? value : undefined

/** The fold's view of one message: its parts, plus the times stamped on the message itself. */
export function turnWorkRow(id: string, parts: readonly WorkPart[], times: WorkMessageTimes = {}): TurnWorkRow {
  let lastWorkIndex = -1
  let lastTextIndex = -1
  let lastWorkBeforeTextIndex = -1
  let tools = 0
  let userDevice = false
  let thoughts = 0
  let inReasoningBlock = false
  const toolCalls: ToolCallLike[] = []
  const starts: number[] = []
  const ends: number[] = []

  parts.forEach((part, index) => {
    // A silent call (a `todo` update) draws no row, so it is not where the work
    // ends: an answer written beside it is still the answer and stays out of the fold.
    const drawnCall = part.type === 'tool-call' && !isSilentTool(part.toolName ?? '')

    if (part.type === 'reasoning' || drawnCall) {
      lastWorkIndex = index
    }

    const reasoningText = part.type === 'reasoning' && typeof part.text === 'string' ? part.text.trim() : ''

    if (reasoningText) {
      if (!inReasoningBlock) {
        thoughts += 1
      }

      inReasoningBlock = true
    } else if (part.type !== 'reasoning') {
      inReasoningBlock = false
    }

    if (part.type === 'text' && typeof part.text === 'string' && part.text.trim()) {
      lastTextIndex = index
      lastWorkBeforeTextIndex = lastWorkIndex
    }

    if (drawnCall && !isVisibleWhenWorkFolded(part.toolName ?? '')) {
      tools += 1
      userDevice ||= ranOnUserDevice(part.args)
      toolCalls.push({
        args: part.args,
        completedAt: part.completedAt,
        isError: part.isError,
        result: part.result,
        toolCallId: part.toolCallId,
        toolName: part.toolName ?? ''
      })
    }

    for (const value of [part.timestamp, part.completedAt]) {
      const at = finiteSeconds(value)

      if (at !== undefined) {
        ends.push(at)
      }
    }

    const start = finiteSeconds(part.timestamp)

    if (start !== undefined) {
      starts.push(start)
    }
  })

  for (const value of [times.timelineTimestamp, times.timelineCompletedAt]) {
    const at = finiteSeconds(value)

    if (at !== undefined) {
      ends.push(at)
    }
  }

  const ownStart = finiteSeconds(times.timelineTimestamp)

  if (ownStart !== undefined) {
    starts.push(ownStart)
  }

  const measured = finiteSeconds(times.durationS)

  return {
    id,
    lastWorkIndex,
    lastTextIndex,
    lastWorkBeforeTextIndex,
    tools,
    thoughts,
    ...(toolCalls.length ? { toolCalls } : {}),
    userDevice,
    ...(starts.length ? { startedAt: Math.min(...starts) } : {}),
    ...(ends.length ? { completedAt: Math.max(...ends) } : {}),
    ...(measured !== undefined ? { durationS: measured } : {})
  }
}

/** "45s", "9m 54s", "1h 2m": a length read at a glance, like the line it heads. */
export function formatWorkDuration(seconds: number): string {
  const total = Math.max(0, Math.round(seconds))

  if (total < 60) {
    return `${total}s`
  }

  if (total < 3600) {
    const s = total % 60

    return s ? `${Math.floor(total / 60)}m ${s}s` : `${Math.floor(total / 60)}m`
  }

  const m = Math.floor((total % 3600) / 60)

  return m ? `${Math.floor(total / 3600)}h ${m}m` : `${Math.floor(total / 3600)}h`
}

type FoldParts = Pick<TurnWorkFold, 'cutoffs' | 'lateAfter'>

interface FoldState extends FoldParts {
  folded: boolean
}

export const TurnWorkFoldContext = createContext<FoldState | null>(null)

function cutoffFor(fold: FoldState | null, messageId: string): number {
  return fold?.folded ? (fold.cutoffs[messageId] ?? -1) : -1
}

/**
 * Whether the fold takes the part (or part group) starting at `index`: work up
 * to the cutoff, and late work after the answer text in the answer's bubble. A
 * part with no index (`Infinity`) is never work.
 */
export function workFolded(fold: FoldParts, messageId: string, index: number): boolean {
  const answerAt = fold.lateAfter[messageId]

  return (
    index <= (fold.cutoffs[messageId] ?? -1) || (answerAt !== undefined && Number.isFinite(index) && index > answerAt)
  )
}

/** Whether the part (or part group) starting at `index` is folded away right now. */
export function useWorkFolded(messageId: string, index: number): boolean {
  const fold = use(TurnWorkFoldContext)

  return fold?.folded ? workFolded(fold, messageId, index) : false
}

/**
 * Marks a bubble that holds nothing but folded work, so it leaves no gap,
 * timestamp or notice behind (styles.css hides a root carrying the mark). A card
 * the fold keeps, or a failure, still shows. A leaf rather than a class on the
 * message root, so a turn settling never re-renders the root.
 */
export function FoldedMessageMark(): ReactNode {
  const messageId = useAuiState(s => s.message.id)
  const whole = cutoffFor(use(TurnWorkFoldContext), messageId) === ALL_PARTS

  const keepsSomething = useAuiState(
    s =>
      s.message.status?.type === 'incomplete' ||
      s.message.content.some(part => part.type === 'tool-call' && isVisibleWhenWorkFolded(part.toolName))
  )

  return whole && !keepsSomething ? <span aria-hidden className="hidden" data-slot="aui_work-folded-message" /> : null
}

/**
 * A text part's own index; assistant-ui hands it only to group components. A
 * part rendered outside an indexed provider (a quote, a standalone text) has
 * none and is never work.
 */
export function useTextPartFolded(messageId: string): boolean {
  const part = useAui().part
  const query = part.source ? (part.query as { index?: unknown } | null) : null
  const index = typeof query?.index === 'number' ? query.index : Number.POSITIVE_INFINITY

  return useWorkFolded(messageId, index)
}

function TurnWorkCollapsedPills({
  hasError,
  overview
}: {
  hasError: boolean
  overview?: TurnActivityOverview
}): ReactNode {
  if (!overview) {
    return null
  }

  return (
    <>
      {overview.pills.length > 0 && (
        <span aria-hidden className="activity-log-pills">
          {overview.pills.slice(0, 4).map(pill => (
            <span className="activity-log-pill" data-stage={pill.stage} key={pill.stage}>
              <ToolIcon
                className="activity-log-pill-icon"
                name={ACTIVITY_STAGE_META[pill.stage].icon}
                size="0.6875rem"
              />
              {pill.label}
            </span>
          ))}
          {overview.pills.length > 4 && <span className="activity-log-pill">+{overview.pills.length - 4}</span>}
        </span>
      )}
      {hasError && <span className="activity-log-error-pill">{overview.failedCount} failed</span>}
    </>
  )
}

function TurnWorkFilterStrip({
  activeFilter,
  hasError,
  onFilterChange,
  overview
}: {
  activeFilter?: ActivityFilter | null
  hasError: boolean
  onFilterChange: (filter: ActivityFilter | null) => void
  overview?: TurnActivityOverview
}): ReactNode {
  if (!overview || (overview.pills.length === 0 && !hasError && !overview.thoughtCount)) {
    return null
  }

  const toggleFilter = (next: ActivityFilter) => {
    onFilterChange(activeFilter === next ? null : next)
  }

  return (
    <div aria-label="Filter activity log" className="activity-log-filter-strip" role="group">
      {overview.thoughtCount && overview.thoughtCount > 0 && (
        <button
          aria-pressed={activeFilter === 'thinking'}
          className="activity-log-pill activity-log-filter-pill"
          data-stage="thinking"
          onClick={() => toggleFilter('thinking')}
          type="button"
        >
          <Codicon className="activity-log-pill-icon" name="sparkle" size="0.6875rem" />
          {overview.thoughtCount} {overview.thoughtCount === 1 ? 'thought' : 'thoughts'}
        </button>
      )}
      {overview.pills.map(pill => (
        <button
          aria-pressed={activeFilter === pill.stage}
          className="activity-log-pill activity-log-filter-pill"
          data-stage={pill.stage}
          key={pill.stage}
          onClick={() => toggleFilter(pill.stage)}
          type="button"
        >
          <ToolIcon className="activity-log-pill-icon" name={ACTIVITY_STAGE_META[pill.stage].icon} size="0.6875rem" />
          {pill.label}
        </button>
      ))}
      {hasError && (
        <button
          aria-pressed={activeFilter === 'failed'}
          className="activity-log-error-pill activity-log-filter-pill"
          data-stage="failed"
          onClick={() => toggleFilter('failed')}
          type="button"
        >
          {overview.failedCount} failed
        </button>
      )}
      {activeFilter && (
        <button className="activity-log-filter-clear" onClick={() => onFilterChange(null)} type="button">
          All
        </button>
      )}
    </div>
  )
}

export interface ActivityControlState {
  filter: ActivityFilter | null
  query: string
  stagesCommand: { open: boolean; seq: number } | null
}

const DEFAULT_ACTIVITY_CONTROL: ActivityControlState = {
  filter: null,
  query: '',
  stagesCommand: null
}

export const ActivityControlContext = createContext<ActivityControlState>(DEFAULT_ACTIVITY_CONTROL)

type ActivityCopyStatus = 'idle' | 'copied' | 'error'

async function runActivityCopy(
  onCopyTrace: () => Promise<void> | void,
  mountedRef: { current: boolean },
  setCopyStatus: (status: ActivityCopyStatus) => void
) {
  try {
    await onCopyTrace()

    if (mountedRef.current) {
      setCopyStatus('copied')
    }
  } catch {
    if (mountedRef.current) {
      setCopyStatus('error')
    }
  }
}

function useActivityCopyStatus(onCopyTrace?: () => Promise<void> | void) {
  const [copyStatus, setCopyStatus] = useState<ActivityCopyStatus>('idle')
  const mountedRef = useRef(true)

  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- imperative unmount guard, not a reactive value mirror
  useEffect(() => {
    return () => {
      mountedRef.current = false
    }
  }, [])

  useEffect(() => {
    if (copyStatus === 'idle') {
      return
    }

    const timer = window.setTimeout(() => {
      if (mountedRef.current) {
        setCopyStatus('idle')
      }
    }, 1600)

    return () => window.clearTimeout(timer)
  }, [copyStatus])

  const copyActivity = useCallback(() => {
    mountedRef.current = true

    if (onCopyTrace) {
      void runActivityCopy(onCopyTrace, mountedRef, setCopyStatus)
    }
  }, [onCopyTrace])

  return { copyActivity, copyStatus }
}

function copyStatusPresentation(copyStatus: ActivityCopyStatus) {
  if (copyStatus === 'copied') {
    return {
      ariaLabel: 'Copied activity trace',
      className: 'activity-log-util-btn-copied',
      icon: 'check',
      tip: 'Copied Markdown trace'
    }
  }

  if (copyStatus === 'error') {
    return {
      ariaLabel: 'Copy activity trace failed',
      className: 'activity-log-util-btn-error',
      icon: 'warning',
      tip: 'Copy failed'
    }
  }

  return { ariaLabel: 'Copy activity trace', className: undefined, icon: 'copy', tip: 'Copy Markdown trace' }
}

function TurnWorkUtilities({
  allStagesCollapsed,
  onCopyTrace,
  onSearchChange,
  onToggleAllStages,
  searchMatchCount,
  searchQuery,
  totalTools
}: {
  allStagesCollapsed?: boolean
  onCopyTrace?: () => Promise<void> | void
  onSearchChange?: (query: string) => void
  onToggleAllStages?: () => void
  searchMatchCount?: number
  searchQuery?: string
  totalTools?: number
}): ReactNode {
  const [searchOpen, setSearchOpen] = useState(false)
  const { copyActivity, copyStatus } = useActivityCopyStatus(onCopyTrace)
  const inputRef = useRef<HTMLInputElement>(null)
  const showSearchInput = searchOpen || Boolean(searchQuery)
  const copyPresentation = copyStatusPresentation(copyStatus)

  useEffect(() => {
    if (searchOpen) {
      inputRef.current?.focus()
    }
  }, [searchOpen])

  if (!onSearchChange && !onToggleAllStages && !onCopyTrace) {
    return null
  }

  return (
    <div className="activity-log-utilities">
      {onSearchChange &&
        (showSearchInput ? (
          <div className="activity-log-search-box">
            <Codicon aria-hidden className="activity-log-search-icon" name="search" size="0.6875rem" />
            <input
              aria-label="Filter activity steps"
              className="activity-log-search-input"
              onChange={event => onSearchChange(event.target.value)}
              onKeyDown={event => {
                if (event.key === 'Escape') {
                  onSearchChange('')
                  setSearchOpen(false)
                }
              }}
              placeholder="Filter steps…"
              ref={inputRef}
              type="text"
              value={searchQuery ?? ''}
            />
            {Boolean(searchQuery?.trim()) && searchMatchCount !== undefined && (
              <span className="activity-log-search-count" data-slot="activity-search-count">
                {totalTools ? `${searchMatchCount}/${totalTools}` : `${searchMatchCount}`}
              </span>
            )}
            <button
              aria-label="Clear activity search"
              className="activity-log-util-btn"
              onClick={() => {
                onSearchChange('')
                setSearchOpen(false)
              }}
              type="button"
            >
              <Codicon name="close" size="0.6875rem" />
            </button>
          </div>
        ) : (
          <Tip label="Search steps">
            <button
              aria-label="Search activity steps"
              className="activity-log-util-btn"
              onClick={() => setSearchOpen(true)}
              type="button"
            >
              <Codicon name="search" size="0.75rem" />
            </button>
          </Tip>
        ))}

      {onToggleAllStages && (
        <Tip label={allStagesCollapsed ? 'Expand all stages' : 'Collapse all stages'}>
          <button
            aria-label={allStagesCollapsed ? 'Expand all stages' : 'Collapse all stages'}
            aria-pressed={Boolean(allStagesCollapsed)}
            className="activity-log-util-btn"
            onClick={onToggleAllStages}
            type="button"
          >
            <Codicon name={allStagesCollapsed ? 'expand-all' : 'collapse-all'} size="0.75rem" />
          </button>
        </Tip>
      )}

      {onCopyTrace && (
        <Tip label={copyPresentation.tip}>
          <button
            aria-label={copyPresentation.ariaLabel}
            className={cn('activity-log-util-btn', copyPresentation.className)}
            onClick={copyActivity}
            type="button"
          >
            <Codicon name={copyPresentation.icon} size="0.75rem" />
          </button>
        </Tip>
      )}
    </div>
  )
}

/** The inline Activity Log header a finished turn's work folds into. */
export const TurnWorkSummary = memo(function TurnWorkSummary({
  activeFilter,
  allStagesCollapsed,
  durationS,
  onCopyTrace,
  onFilterChange,
  onSearchChange,
  onToggle,
  onToggleAllStages,
  open,
  overview,
  searchMatchCount,
  searchQuery,
  userDevice
}: {
  activeFilter?: ActivityFilter | null
  allStagesCollapsed?: boolean
  durationS?: number
  onCopyTrace?: () => Promise<void> | void
  onFilterChange?: (filter: ActivityFilter | null) => void
  onSearchChange?: (query: string) => void
  onToggle: () => void
  onToggleAllStages?: () => void
  open: boolean
  overview?: TurnActivityOverview
  searchMatchCount?: number
  searchQuery?: string
  userDevice: boolean
}): ReactNode {
  const { t } = useI18n()
  const copy = t.assistant.thread
  const hasError = Boolean(overview && overview.failedCount > 0)
  const label = durationS === undefined ? copy.worked : copy.workedFor(formatWorkDuration(durationS))
  const interactiveFilters = open && Boolean(onFilterChange)

  return (
    <div
      className="min-w-0"
      data-activity-open={open ? '' : undefined}
      data-conversation-scaffold=""
      data-slot="aui_turn-work-summary"
    >
      <div className={cn('activity-log-bar', interactiveFilters && 'activity-log-bar-open')}>
        <button
          aria-expanded={open}
          className="activity-log-header"
          data-slot="disclosure-row-toggle"
          onClick={onToggle}
          type="button"
        >
          <span aria-hidden className={cn('activity-log-status', hasError && 'activity-log-status-error')}>
            <Codicon name={hasError ? 'warning' : 'check'} size="0.8125rem" />
          </span>
          <span className="activity-log-title">{label}</span>
          {!interactiveFilters && <TurnWorkCollapsedPills hasError={hasError} overview={overview} />}
          {userDevice && <UserDeviceMark />}
          <Codicon
            aria-hidden
            className={cn('activity-log-chevron', open && 'rotate-180')}
            name="chevron-down"
            size="0.8125rem"
          />
        </button>

        {interactiveFilters && onFilterChange && (
          <TurnWorkFilterStrip
            activeFilter={activeFilter}
            hasError={hasError}
            onFilterChange={onFilterChange}
            overview={overview}
          />
        )}

        {interactiveFilters && (
          <TurnWorkUtilities
            allStagesCollapsed={allStagesCollapsed}
            onCopyTrace={onCopyTrace}
            onSearchChange={onSearchChange}
            onToggleAllStages={onToggleAllStages}
            searchMatchCount={searchMatchCount}
            searchQuery={searchQuery}
            totalTools={overview ? overview.totalTools + (overview.thoughtCount ?? 0) : undefined}
          />
        )}
      </div>
    </div>
  )
})
