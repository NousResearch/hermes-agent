import { useAuiState } from '@assistant-ui/react'
import { useStore } from '@nanostores/react'
import { createContext, memo, type ReactNode, use, useMemo } from 'react'

import { useSessionView } from '@/app/chat/session-view'
import { cronUndoJobs } from '@/components/assistant-ui/tool/cron-undo'
import { delegateRowsFromCall } from '@/components/assistant-ui/tool/delegate-model'
import { formatDurationSeconds, parseMaybeObject, toolCallFailed } from '@/components/assistant-ui/tool/fallback-model'
import { summarizeToolRun } from '@/components/assistant-ui/tool/run-summary'
import { ranOnUserDevice, UserDeviceMark } from '@/components/assistant-ui/tool/user-device-badge'
import { WorkTaskList, type WorkTaskRowModel, workTaskStatus } from '@/components/assistant-ui/tool/work-task'
import { SCAFFOLD_LABEL_CLASS, SCAFFOLD_META_CLASS, ScaffoldRow } from '@/components/chat/scaffold-row'
import { useI18n } from '@/i18n'
import type { Translations } from '@/i18n/types'
import { connectorTitle } from '@/lib/connector-tools'
import { hasReadableReasoning } from '@/lib/reasoning-blocks'
import { isSilentTool, keepsWhenWorkFolded } from '@/lib/tool-render-class'
import { useSessionSlice } from '@/lib/use-session-slice'
import { $subagentsBySession } from '@/store/subagents'

/**
 * A finished turn's work folds where it happened.
 *
 * While the agent works, every thought and tool call is its own one-line row,
 * with whatever it said between them. Once the turn settles, the thoughts and
 * calls fold into "Worked for 1m 3s" lines, one per unbroken run of work, each at
 * the place its run began (`TurnWorkRun`): nothing the reader watched changes
 * order. Opening a line brings back its own rows, and each row still opens onto
 * its command and output.
 *
 * Prose never folds. Anything the agent wrote for the user (a report before a
 * last check, a note between two calls) stays in view where it was written; the
 * cutoffs below only ever hide thoughts and tool rows.
 *
 * "Work" is everything up to the turn's last thought or tool call, across every
 * bubble the turn spans (the live view spreads one turn over several bubbles,
 * history folds it into one, and both have to agree). The prose after that is
 * the answer and stays put. A thought or call that lands after the answer (a
 * late reasoning or tool event) folds too, but never takes the answer with it,
 * whether it arrives in a bubble of its own or history appends it to the
 * answer's bubble.
 */

/** One delegated child, as the summary's task list needs it. */
export interface TurnWorkTask extends WorkTaskRowModel {
  delegationId?: string
}

export interface TurnWorkConnection {
  action: string
  failed: boolean
  names: string[]
  skipped?: boolean
}
/** One tool call the fold hides, with only what the summary line needs. */
export interface TurnWorkAction {
  connection?: TurnWorkConnection
  durationS?: number
  /** A tool row (or connection receipt) the reader can open for the result. */
  hasDetail: boolean
  id: string
  /** A settled, non-connection action's own words, from the run summarizer. */
  label: string
  tasks?: TurnWorkTask[]
  toolName: string
}

/** A message's parts between two things that stay in view (prose, a kept card), both ends included. */
export interface TurnWorkSpan {
  from: number
  to: number
}

interface RowWorkSpan extends TurnWorkSpan {
  /** Index of the first readable thought or drawn call; -1 when the span holds none. */
  at: number
  calls: number
  userDevice: boolean
  startedAt?: number
  completedAt?: number
}

/** An unbroken run of folded work, across every bubble it spans. */
export interface TurnWorkRun {
  /** The message and part the run begins at, which is where its line goes. */
  id: string
  at: number
  /** Something in view comes before the run in that same message, so its line goes between the parts. */
  inside: boolean
  /** How many of the turn's `actions` are this run's. None: thoughts alone, already one line each, so they never fold. */
  calls: number
  spans: Readonly<Record<string, TurnWorkSpan>>
  userDevice: boolean
  durationS?: number
}

/** One message of a response, as the fold needs it. */
export interface TurnWorkRow {
  /** The message cut at everything that stays in view; a message with no such part is one span. */
  spans: readonly RowWorkSpan[]
  /** The calls this row contributes to the turn's work summary. */
  actions: TurnWorkAction[]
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
  /** Unix seconds: earliest part start, latest part end, and the measured turn length. */
  startedAt?: number
  completedAt?: number
  durationS?: number
}

/** Every part of a message that lies wholly before the turn's last piece of work. */
export const ALL_PARTS = Number.MAX_SAFE_INTEGER

export interface TurnWorkFold {
  /** The calls the folded work hides, in turn order. */
  actions: TurnWorkAction[]
  /** Per message id: parts at or below this index are work, the rest are the answer. */
  cutoffs: Readonly<Record<string, number>>
  /** Per answer message id holding late work after its text: parts past this index (the answer text) fold too. */
  lateAfter: Readonly<Record<string, number>>
  /** The turn's runs of work, in order. */
  runs: readonly TurnWorkRun[]
  durationS?: number
}

/** The end of work so far once its next piece is known: unknown while that piece's own end is. */
const latest = (before: number | undefined, end: number | undefined) =>
  end === undefined ? undefined : Math.max(before ?? end, end)

/**
 * The runs a turn's work falls into. A lone run is the turn's work, so it reports the turn's length;
 * several each report their own first start to last end, or no length when the stored rows lack one.
 */
function turnWorkRuns(rows: readonly TurnWorkRow[], turnDurationS?: number): TurnWorkRun[] {
  const runs: {
    completedAt?: number
    run: TurnWorkRun & { spans: Record<string, TurnWorkSpan> }
    startedAt?: number
  }[] = []
  let current: (typeof runs)[number] | undefined

  for (const row of rows) {
    row.spans.forEach((span, index) => {
      if (index > 0) {
        current = undefined
      }

      if (span.at < 0) {
        return
      }

      if (!current) {
        const run = { at: span.at, calls: 0, id: row.id, inside: index > 0, spans: {}, userDevice: false }
        current = { run, startedAt: span.startedAt }
        runs.push(current)
      }

      current.completedAt = latest(current.completedAt, span.completedAt)
      current.run.calls += span.calls
      current.run.spans[row.id] = { from: span.from, to: span.to }
      current.run.userDevice ||= span.userDevice
    })
  }

  return runs.map(({ completedAt, run, startedAt }) => {
    const own = startedAt !== undefined && completedAt !== undefined ? Math.round(completedAt - startedAt) : 0
    const durationS = runs.length === 1 ? turnDurationS : own > 0 ? own : undefined

    return { ...run, ...(durationS !== undefined ? { durationS } : {}) }
  })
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

  rows.forEach((row, index) => {
    const lateWork = isLateWork(row, index)

    cutoffs[row.id] = index < boundary || lateWork ? ALL_PARTS : index === boundary ? boundaryCut : -1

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

  const rounded = durationS === undefined ? undefined : Math.round(durationS)

  return {
    actions: rows.flatMap(row => row.actions),
    cutoffs,
    lateAfter,
    runs: turnWorkRuns(rows, rounded),
    ...(rounded !== undefined ? { durationS: rounded } : {})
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
  toolResultMetadata?: { duration_s?: unknown }
  type: string
}

interface WorkMessageTimes {
  durationS?: unknown
  timelineCompletedAt?: unknown
  timelineTimestamp?: unknown
}

export const finiteSeconds = (value: unknown): number | undefined =>
  typeof value === 'number' && Number.isFinite(value) && value > 0 ? value : undefined

/** A call's own length: its reported duration, else its start and end. Never the turn's. */
export function toolCallDurationS(part: {
  completedAt?: number
  timestamp?: number
  toolResultMetadata?: { duration_s?: unknown }
}): number | undefined {
  const reported = finiteSeconds(part.toolResultMetadata?.duration_s)

  if (reported !== undefined) {
    return reported
  }

  const start = finiteSeconds(part.timestamp)
  const end = finiteSeconds(part.completedAt)

  return start !== undefined && end !== undefined && end > start ? end - start : undefined
}

function connectionNames(args: unknown): string[] {
  const input = parseMaybeObject(args)

  if (Object.keys(input).length === 0) {
    const name = typeof args === 'string' ? args.trim() : ''

    return name ? [name.toLowerCase()] : []
  }

  const raw = input.connectors ?? input.connector
  const entries = Array.isArray(raw) ? raw : raw === undefined ? [] : [raw]

  return entries.flatMap(entry => {
    if (typeof entry === 'string') {
      const name = entry.trim()

      return name ? [name.toLowerCase()] : []
    }

    const record = parseMaybeObject(entry)
    const name =
      typeof record.name === 'string' ? record.name : typeof record.connector === 'string' ? record.connector : ''

    return name.trim() ? [name.trim().toLowerCase()] : []
  })
}

function connectionAction(part: WorkPart): TurnWorkConnection | undefined {
  if (part.toolName !== 'manage_connections') {
    return undefined
  }

  const action = (() => {
    const value = parseMaybeObject(part.args).action

    return typeof value === 'string' && value.trim() ? value.trim() : 'status'
  })()
  const names = connectionNames(part.args)

  if (action === 'status' || action === 'display') {
    return { action, failed: part.result !== undefined && toolFailed(part), names }
  }

  const result = parseMaybeObject(part.result)
  const targets = Array.isArray(result.targets) ? result.targets.map(parseMaybeObject) : []
  const states = targets.flatMap(target => (typeof target.state === 'string' ? [target.state] : []))
  const connectedNames = targets.flatMap(target =>
    target.state === 'connected' && typeof target.name === 'string' && target.name.trim()
      ? [target.name.trim().toLowerCase()]
      : []
  )
  const skippedNames = targets.flatMap(target =>
    target.state === 'skipped' && typeof target.name === 'string' && target.name.trim()
      ? [target.name.trim().toLowerCase()]
      : []
  )
  const allSkipped = !toolFailed(part) && states.length > 0 && states.every(state => state === 'skipped')
  const failed = toolFailed(part) || (states.length > 0 && connectedNames.length === 0 && !allSkipped)

  return {
    action,
    failed,
    names: connectedNames.length > 0 ? connectedNames : allSkipped && skippedNames.length > 0 ? skippedNames : names,
    ...(allSkipped ? { skipped: true } : {})
  }
}

function toolFailed(part: WorkPart): boolean {
  return toolCallFailed({ isError: part.isError, result: part.result, toolName: part.toolName })
}

/** The summary's view of one hidden call: its own words, length, and detail. */
function turnWorkAction(rowId: string, index: number, part: WorkPart): TurnWorkAction {
  const toolName = part.toolName ?? ''
  const id = part.toolCallId ?? `${rowId}:${index}`
  const durationS = toolCallDurationS(part)
  const hasDetail = part.result !== undefined || part.completedAt !== undefined || part.isError === true

  if (toolName === 'delegate_task') {
    const sealedWithoutResult = part.result === undefined && part.completedAt !== undefined
    const backgroundDispatched = parseMaybeObject(part.result).status === 'dispatched'
    const ownTasks = !toolFailed(part) && !sealedWithoutResult && !backgroundDispatched
    const tasks = ownTasks
      ? delegateRowsFromCall(part.args, part.result, part.toolCallId ?? '').map(row => {
          const childDuration = finiteSeconds(row.durationSeconds)

          return {
            activity: row.activity,
            ...(row.delegationId ? { delegationId: row.delegationId } : {}),
            ...(childDuration !== undefined ? { durationSeconds: childDuration } : {}),
            goal: row.goal,
            id: row.id,
            ...(row.sessionId ? { sessionId: row.sessionId } : {}),
            status: workTaskStatus(row.status)
          }
        })
      : []

    return {
      ...(durationS !== undefined ? { durationS } : {}),
      hasDetail: true,
      id,
      label: tasks.length > 0 ? '' : summarizeToolRun([{ args: part.args, result: part.result, toolName }], false),
      ...(tasks.length > 0 ? { tasks } : {}),
      toolName
    }
  }

  const connection = connectionAction(part)
  const label = connection
    ? ''
    : summarizeToolRun(
        [
          {
            args: part.args,
            ...(part.isError !== undefined ? { isError: part.isError } : {}),
            result: part.result,
            toolName
          }
        ],
        false
      )

  return {
    ...(connection ? { connection } : {}),
    ...(durationS !== undefined ? { durationS } : {}),
    hasDetail,
    id,
    label: label || toolName,
    toolName
  }
}

const isProse = (part: WorkPart) => part.type === 'text' && typeof part.text === 'string' && part.text.trim() !== ''
const isDrawnCall = (part: WorkPart) => part.type === 'tool-call' && !isSilentTool(part.toolName ?? '')
const isKeptCard = (part: WorkPart) => keepsWhenWorkFolded({ result: part.result, toolName: part.toolName ?? '' })
const isReadableThought = (part: WorkPart) =>
  part.type === 'reasoning' && typeof part.text === 'string' && hasReadableReasoning(part.text)

/** A message's parts, cut at each one that stays in view: prose and the cards the fold keeps. */
function workSpans(parts: readonly WorkPart[]): RowWorkSpan[] {
  const spanFrom = (from: number): RowWorkSpan => ({ at: -1, calls: 0, from, to: ALL_PARTS, userDevice: false })
  const spans = [spanFrom(0)]

  parts.forEach((part, index) => {
    const span = spans.at(-1)!
    const call = isDrawnCall(part)

    if (isProse(part) || (call && isKeptCard(part))) {
      span.to = index - 1
      spans.push(spanFrom(index + 1))

      return
    }

    if (!call && !isReadableThought(part)) {
      return
    }

    if (span.at < 0) {
      span.at = index
      span.startedAt = finiteSeconds(part.timestamp)
    }

    // A stored thought carries only its row's time, written as the thought ended.
    span.completedAt = latest(
      span.completedAt,
      finiteSeconds(part.completedAt) ?? (call ? undefined : finiteSeconds(part.timestamp))
    )

    if (call) {
      span.calls += 1
      span.userDevice ||= ranOnUserDevice(part)
    }
  })

  return spans
}

/** The fold's view of one message: its parts, plus the times stamped on the message itself. */
export function turnWorkRow(id: string, parts: readonly WorkPart[], times: WorkMessageTimes = {}): TurnWorkRow {
  let lastWorkIndex = -1
  let lastTextIndex = -1
  let lastWorkBeforeTextIndex = -1
  let tools = 0
  const actions: TurnWorkAction[] = []
  const starts: number[] = []
  const ends: number[] = []

  parts.forEach((part, index) => {
    // A silent call (a `todo` update) draws no row, so it is not where the work
    // ends: an answer written beside it is still the answer and stays out of the fold.
    const drawnCall = isDrawnCall(part)

    if (part.type === 'reasoning' || drawnCall) {
      lastWorkIndex = index
    }

    if (isProse(part)) {
      lastTextIndex = index
      lastWorkBeforeTextIndex = lastWorkIndex
    }

    if (drawnCall && !isKeptCard(part)) {
      tools += 1
      actions.push(turnWorkAction(id, index, part))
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
    actions,
    id,
    lastTextIndex,
    lastWorkBeforeTextIndex,
    lastWorkIndex,
    spans: workSpans(parts),
    tools,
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
  /** Per message id: parts in view although they are work, of a run the reader opened or one of thoughts alone. */
  shown?: Readonly<Record<string, readonly TurnWorkSpan[]>>
  /** Per message id and part index: the line of a run that begins between that message's parts. */
  lines?: Readonly<Record<string, Readonly<Record<number, ReactNode>>>>
  /** Tool-call ids whose rows a summary draws itself; their own cards stay hidden. */
  summaryOwned: ReadonlySet<string>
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
export function partFolded(fold: FoldState | null, messageId: string, index: number): boolean {
  return (
    fold?.folded === true &&
    workFolded(fold, messageId, index) &&
    !fold.shown?.[messageId]?.some(span => index >= span.from && index <= span.to)
  )
}

/** The line of the run that begins at one of the message's parts `from`..`to`, for the part group drawing them. */
export function workLineAt(fold: FoldState | null, messageId: string, from: number, to: number): ReactNode {
  const lines = fold?.lines?.[messageId]
  const at = lines && Object.keys(lines).find(index => Number(index) >= from && Number(index) <= to)

  return at === undefined ? null : lines![Number(at)]
}

/**
 * Marks a bubble that holds nothing but folded work, so it leaves no gap,
 * timestamp or notice behind (styles.css hides a root carrying the mark). A card
 * the fold keeps, or a failure, still shows. A leaf rather than a class on the
 * message root, so a turn settling never re-renders the root.
 */
export const FoldedMessageMark = memo(function FoldedMessageMark(): ReactNode {
  const fold = use(TurnWorkFoldContext)
  const hidden = useAuiState(s => {
    if (cutoffFor(fold, s.message.id) !== ALL_PARTS || fold?.shown?.[s.message.id]) {
      return false
    }

    // A job Hermes saved without a card keeps its bubble: the Undo under it must stay in sight.
    return !(
      s.message.status?.type === 'incomplete' ||
      s.message.content.some(
        part =>
          (part.type === 'tool-call' && keepsWhenWorkFolded({ result: part.result, toolName: part.toolName })) ||
          (part.type === 'text' && part.text.trim() !== '')
      ) ||
      cronUndoJobs(s.message.content).length > 0
    )
  })

  return hidden ? <span aria-hidden className="hidden" data-slot="aui_work-folded-message" /> : null
})

const SettledTasks = memo(function SettledTasks({ tasks }: { tasks: readonly TurnWorkTask[] }) {
  const live = useSessionSlice($subagentsBySession, useStore(useSessionView().$runtimeId))
  const rows = useMemo(() => {
    if (live.length === 0) {
      return tasks
    }

    return tasks.map((task, index) => {
      // A later turn can repeat the goal. Only enrich from this call's own child.
      const child = live.find(
        row =>
          row.id === `delegate-tool:${task.id}` ||
          (task.delegationId &&
            row.delegationId === task.delegationId &&
            row.taskIndex === index &&
            row.goal === task.goal)
      )

      if (!child) {
        return task
      }

      const steps = child.stream.filter(entry => entry.kind !== 'summary').map(entry => entry.text)
      const sessionId = task.sessionId ?? child.sessionId

      return {
        ...task,
        ...(sessionId ? { sessionId } : {}),
        activity: [...steps, ...task.activity]
      }
    })
  }, [live, tasks])

  return <WorkTaskList tasks={rows} />
})

/** The line one run of a finished turn's work folds into. */
export const TurnWorkSummary = memo(function TurnWorkSummary({
  action,
  actions,
  durationS,
  onToggle,
  open,
  userDevice
}: {
  /** The one call this run did, when it did exactly one. */
  action?: TurnWorkAction
  actions: readonly TurnWorkAction[]
  durationS?: number
  onToggle?: () => void
  open: boolean
  userDevice: boolean
}): ReactNode {
  const { t } = useI18n()
  const copy = t.assistant.thread.work
  const tasks = action?.tasks && action.tasks.length > 0 ? action.tasks : undefined
  const runningTasks = tasks?.filter(task => task.status === 'checking') ?? []
  const completeTasks = tasks?.filter(task => task.status === 'complete').length ?? 0

  if (tasks && runningTasks.length > 0) {
    return (
      <div className="min-w-0" data-slot="aui_turn-work-summary">
        <WorkTaskList tasks={tasks} />
      </div>
    )
  }

  if (tasks) {
    const failed = completeTasks < tasks.length
    const label = failed ? copy.tasksFinished(completeTasks, tasks.length) : copy.tasksComplete(tasks.length)
    const details = tasks.length > 0

    return (
      <div className="min-w-0" data-conversation-scaffold="" data-slot="aui_turn-work-summary">
        <ScaffoldRow onToggle={details ? onToggle : undefined} open={open}>
          <span className={SCAFFOLD_LABEL_CLASS}>{label}</span>
          {userDevice && <UserDeviceMark />}
        </ScaffoldRow>
        {details && open && <SettledTasks tasks={tasks} />}
      </div>
    )
  }

  const label = action
    ? actionLabel(action, copy)
    : durationS === undefined
      ? t.assistant.thread.worked
      : t.assistant.thread.workedFor(formatWorkDuration(durationS))
  const actionDuration = action?.durationS
  const details = actions.length > 1 || Boolean(action?.hasDetail)

  return (
    <div className="min-w-0" data-conversation-scaffold="" data-slot="aui_turn-work-summary">
      <ScaffoldRow onToggle={details ? onToggle : undefined} open={open}>
        <span className={SCAFFOLD_LABEL_CLASS}>{label}</span>
        {actionDuration !== undefined && (
          <span className={SCAFFOLD_META_CLASS}> · {formatDurationSeconds(actionDuration)}</span>
        )}
        {userDevice && <UserDeviceMark />}
      </ScaffoldRow>
    </div>
  )
})

type WorkCopy = Translations['assistant']['thread']['work']

/** A connection call's own words: what it checked or which app it settled. */
function actionLabel(action: TurnWorkAction, copy: WorkCopy): string {
  const connection = action.connection

  if (!connection) {
    return action.label
  }

  const names = connection.names.map(connectorTitle).join(', ')

  if (connection.failed) {
    return copy.couldNotConnect(names)
  }

  if (connection.skipped) {
    return copy.skipped(names)
  }
  switch (connection.action) {
    case 'connect':
      return copy.connected(names)
    case 'reconnect':
      return copy.reconnected(names)
    case 'rename':
      return copy.renamed(names)
    case 'install':
      return copy.installed(names)
    case 'enable':
      return copy.enabled(names)
    case 'disable':
      return copy.disabled(names)
    case 'remove':
      return copy.removed(names)
    case 'authorize':
      return copy.authorized(names)
    default:
      return copy.checkedConnections
  }
}
