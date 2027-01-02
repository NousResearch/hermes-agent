import { firstStringField, normalize } from '@/lib/text'
import {
  type DelegationTaskOutcome,
  type SettledSubagentOutcome,
  subagentCallKey,
  type SubagentStatus
} from '@/store/subagents'

import type { AgentTrace } from './agent-trace-model'
import { numberValue, parseMaybeObject } from './fallback-model'

/**
 * A delegation runs somewhere the transcript can't see: the tool call carries
 * the goals it dispatched, the subagent store carries what those children are
 * actually doing, and the tool result carries how they finished. One row is
 * all three of those views of the same child.
 */
export interface DelegateRow {
  /** Latest relayed activity, oldest → newest. The card tickers the tail. */
  activity: string[]
  durationSeconds?: number
  goal: string
  id: string
  /** The call's delegation id, when its result carried one — the exact join key
   *  against the subagent store, which stamps the same id on every native child. */
  delegationId?: string
  model?: string
  /** The child's own session id, when it reported one — opens its window. */
  sessionId?: string
  status: DelegateRowStatus
  /** No child was ever built for this task (its backend, or the whole call,
   *  was refused), so no live or settled child can describe it. */
  refused?: boolean
  /** The answer or error itself, when `activity` ends with a notice after it. */
  result?: string
  /** The latest tool call, as a line of text. */
  step?: string
  /** When it started, ended and called its tools; absent when nothing live ever described it. */
  trace?: AgentTrace
  /** A subagent at work that takes instructions and a stop, by its `id`. */
  steerable?: boolean
  /** Set on a helper: an agent that one of this call's own agents started. */
  helper?: { depth: number; parentId: string }
}

/**
 * `dispatched` is the state the other two sources can't describe: a background
 * delegation whose children outlived the turn, seen from a transcript that has
 * been reloaded since. It is running, but nothing here is watching it, so it
 * must not spin.
 */
export type DelegateRowStatus = SubagentStatus | 'dispatched'

const field = (record: Record<string, unknown>, key: string): string => firstStringField(record, [key])

// A steer the child accepted after its last delivery boundary rides only as the
// typed `missed_steer` field (never inside `summary`); same wording as
// `agent/subagents/steer_notice.py::missed_steer_note`.
const missedSteerNote = (entry: Record<string, unknown>): string => {
  const steer = field(entry, 'missed_steer')

  return steer.trim() ? `[steer did not land — the subagent finished before it could be delivered: ${steer}]` : ''
}

/** The goals a `delegate_task` call dispatched, in task order. */
export function delegateGoals(args: unknown): string[] {
  const record = parseMaybeObject(args)
  const tasks = Array.isArray(record.tasks) ? record.tasks : []

  if (tasks.length > 0) {
    return tasks.map((task, index) => field(parseMaybeObject(task), 'goal') || `Task ${index + 1}`)
  }

  const goal = field(record, 'goal')

  return goal ? [goal] : []
}

// These readers take the parsed result: a large one is parsed once per call.
type ResultRecord = Record<string, unknown>

function resultRows(record: ResultRecord): Record<string, unknown>[] {
  const results = Array.isArray(record.results) ? record.results : []

  return results.map(parseMaybeObject)
}

// The delegate tool settles result rows with statuses like 'ok', 'error',
// 'timeout', 'failed'/'failure' (agent/subagents/progress.py). Anything that is
// not a success must render as failed — mapping unknown statuses to
// 'completed' hid timed-out children behind a green check (#73728, #85492).
function settledRowStatus(status: string): DelegateRowStatus {
  if (status === 'cancelled' || status === 'interrupted') {
    // A stopped or never-started child (cancelled first) is
    // not a failure of its own: the same reading the subagent store gives it.
    return 'interrupted'
  }

  return status === '' || status === 'ok' || status === 'completed' ? 'completed' : 'failed'
}

function dispatchedGoals(record: ResultRecord): string[] {
  if (field(record, 'status') !== 'dispatched') {
    return []
  }

  return Array.isArray(record.goals) ? record.goals.filter((goal): goal is string => typeof goal === 'string') : []
}

/**
 * Entries a background handle already settles, by task index: tasks its
 * backend refused (no child ever runs, so nothing else will report them) and
 * units the scheduler ran inline instead (no async outcome follows).
 */
function handleEntries(record: ResultRecord): Map<number, { entry: Record<string, unknown>; refused: boolean }> {
  const entries = new Map<number, { entry: Record<string, unknown>; refused: boolean }>()

  if (field(record, 'status') !== 'dispatched') {
    return entries
  }

  for (const key of ['inline_results', 'refused'] as const) {
    for (const entry of (Array.isArray(record[key]) ? record[key] : []).map(parseMaybeObject)) {
      const index = numberValue(entry.task_index)

      if (index !== null && index >= 0) {
        entries.set(index, { entry, refused: key === 'refused' })
      }
    }
  }

  return entries
}

// The call itself was refused (`{"error": ...}`, no handle, no results):
// nothing ran, which the backend reports for each released child as stopped.
const refusedCallError = (record: ResultRecord): string =>
  field(record, 'status') === 'dispatched' || Array.isArray(record.results) ? '' : field(record, 'error')

/**
 * The rows a call describes on its own — before any live subagent state is
 * layered on. This is what a rehydrated transcript has to work with: the goals
 * it dispatched, and whatever the result said about how they went.
 *
 * A call with no result yet is still being placed, so its rows read as
 * running; the moment a background dispatch answers, they drop to parked.
 */
export function delegateRowsFromCall(args: unknown, result: unknown, toolCallId = ''): DelegateRow[] {
  const goals = delegateGoals(args)
  const record = parseMaybeObject(result)
  const finished = resultRows(record)
  const dispatched = dispatchedGoals(record)
  const titles = goals.length > 0 ? goals : dispatched.length > 0 ? dispatched : finished.map(() => 'Delegated task')
  const idle: DelegateRowStatus = result === undefined ? 'running' : 'dispatched'
  // Both the settled combined result and the background dispatch handle name
  // the delegation; native children carry the same id, so it is the one join
  // key that survives a repeated goal string (#136532).
  const delegationId = field(record, 'delegation_id') || undefined
  const handled = handleEntries(record)
  const callError = result === undefined ? '' : refusedCallError(record)

  return titles.map((goal, index) => {
    const id = `${toolCallId}:${index}`

    if (callError) {
      return { activity: [callError], goal, id, refused: true, status: 'interrupted' }
    }

    const fromHandle = handled.get(index)
    const entry = finished[index] ?? fromHandle?.entry
    // A task with no summary (refused, failed, timed out) shows its error instead, before any missed-steer
    // note — the completion notice's order, so the note never reads as the failure's reason.
    const summary = entry ? field(entry, 'summary') || field(entry, 'error') : ''
    const missed = entry ? missedSteerNote(entry) : ''

    return {
      activity: [summary, missed].filter(Boolean),
      delegationId,
      durationSeconds: entry ? (numberValue(entry.duration_seconds) ?? undefined) : undefined,
      goal,
      id,
      model: entry ? field(entry, 'model') || undefined : undefined,
      ...(fromHandle?.refused ? { refused: true } : {}),
      ...(summary && missed ? { result: summary } : {}),
      status: entry ? settledRowStatus(field(entry, 'status')) : idle
    }
  })
}

/** A child as the card reads it: a live store row, or a pruned child's compact outcome. */
type DelegateChild = SettledSubagentOutcome

export function traceOfChild(child: DelegateChild): AgentTrace | undefined {
  if (child.status === 'queued' || !child.startedAt) {
    return undefined
  }

  return {
    ...(child.status === 'running' ? { heardAt: child.heardAt } : { endedAt: child.updatedAt }),
    startedAt: Math.min(child.startedAt, child.steps?.[0]?.at ?? child.startedAt),
    steps: child.steps ?? []
  }
}

function fromSubagent(live: DelegateChild, fallbackId: string, fallbackGoal: string): DelegateRow {
  return {
    activity: live.stream.map(entry => entry.text).filter(Boolean),
    durationSeconds: live.durationSeconds,
    goal: live.goal || fallbackGoal,
    id: live.id || fallbackId,
    model: live.model,
    // Activity is one line per entry; the answer keeps its own lines, as it reads after a reload.
    ...(live.status === 'completed' && live.summary ? { result: live.summary } : {}),
    sessionId: live.sessionId,
    status: live.status,
    // The stand-in row of a gateway that reports no subagents names no real one.
    ...(live.status === 'running' && !live.id.startsWith('delegate-tool:') ? { steerable: true } : {}),
    step: live.stream.findLast(entry => entry.kind === 'tool')?.text,
    trace: traceOfChild(live)
  }
}

// One child reports progress at a time, so all other rows of a fan-out come out
// the same. The store replaces a child to change it; hand back the same row for
// the same child and call row, and memoized task rows skip their render.
const childRows = new WeakMap<DelegateChild, { row: DelegateRow; value: DelegateRow }>()

function rowOfChild(child: DelegateChild, row: DelegateRow): DelegateRow {
  const known = childRows.get(child)

  if (known?.row === row) {
    return known.value
  }

  // The row keeps its call's id, so a durable outcome can still settle a live child left waiting.
  const value = { ...fromSubagent(child, row.id, row.goal), delegationId: row.delegationId }
  childRows.set(child, { row, value })

  return value
}

/** Positions in `children` by a key, each list in store order. */
function indexChildren<K>(children: readonly DelegateChild[], keyOf: (child: DelegateChild) => K): Map<K, number[]> {
  const index = new Map<K, number[]>()

  children.forEach((child, position) => {
    const key = keyOf(child)
    const positions = index.get(key)

    if (positions) {
      positions.push(position)
    } else {
      index.set(key, [position])
    }
  })

  return index
}

/**
 * Layer the session's live subagents over the rows a call describes.
 *
 * Four joins, narrowest first. The delegate fallback (used when the gateway
 * relays no native `subagent.*` events) keys its rows off the tool call id, so
 * those match exactly. Native children stamp the call's delegation id, so a
 * result that carries it joins exactly — even when two delegations share a
 * goal string, which is how an older card used to re-adopt a newer call's
 * workers (#136532). Without it (old transcripts, no live transcripts, a
 * foreground call whose result hasn't arrived), the goal string verbatim
 * from the same arguments this call was built from is the
 * next best key. Failing both, task order is how the delegate tool numbers its
 * children — but only trust it when the two sides agree on how many there are,
 * or a second delegation in the same turn will claim the first one's workers.
 * A live child stamped with a different delegation id is another call's
 * worker, so no join may hand it to this row; a child with no id at all (its
 * batch had no live-transcript id) can still be matched by goal or order.
 *
 * Live state wins wherever it exists: a settled result tells you a child
 * finished, but only the store knows what it is doing right now.
 */
// A child of this call carries the call's bare delegation id; splitting one
// call into async units keeps that id as the unit ids' prefix (…-1, …-2).
const sameDelegation = (childDelegationId: string | undefined, callDelegationId: string): boolean =>
  childDelegationId === callDelegationId || (childDelegationId?.startsWith(`${callDelegationId}-`) ?? false)

export function mergeDelegateRows(
  rows: readonly DelegateRow[],
  live: readonly DelegateChild[],
  toolCallId = ''
): DelegateRow[] {
  if (live.length === 0) {
    return [...rows]
  }

  // Every join takes the first child in store order that no row has yet. Look
  // the candidates up by key instead of scanning the whole list for each row.
  const claimed = new Set<number>()

  const claim = (
    candidates: readonly number[] | undefined,
    matches: (candidate: DelegateChild) => boolean = () => true
  ): DelegateChild | undefined => {
    const position = candidates?.find(candidate => !claimed.has(candidate) && matches(live[candidate]))

    if (position === undefined) {
      return undefined
    }

    claimed.add(position)

    return live[position]
  }

  const idIndex = indexChildren(live, child => child.id)
  const taskIndex = indexChildren(live, child => child.taskIndex)

  // A refused row never had a child: any child a join found for it would be
  // another call's (or another task's) that merely shares its goal.
  const prefix = toolCallId ? `delegate-tool:${toolCallId}:` : ''
  const byId = rows.map((row, index) => (prefix && !row.refused ? claim(idIndex.get(`${prefix}${index}`)) : undefined))

  // Match the call and its original index before consulting goal text. A live
  // preview can be truncated, or identical to the goal of a failed sibling.
  const byDelegation = rows.map((row, index) =>
    row.delegationId && !row.refused && byId[index] === undefined
      ? claim(taskIndex.get(index), c => sameDelegation(c.delegationId, row.delegationId!))
      : undefined
  )

  // A child stamped with another call's delegation id is never this row's. A
  // child with no id (its batch had no live-transcript id) stays fuzzy-joinable.
  const ours = (row: DelegateRow, c: DelegateChild): boolean =>
    !row.refused && (!row.delegationId || !c.delegationId || sameDelegation(c.delegationId, row.delegationId))

  let goalIndex: Map<string, number[]> | undefined

  const byGoal = rows.map((row, index) => {
    const exact = byId[index] ?? byDelegation[index]

    if (exact || row.refused) {
      return exact
    }

    goalIndex ??= indexChildren(live, child => normalize(child.goal))

    return claim(goalIndex.get(normalize(row.goal)), c => ours(row, c))
  })

  const sameShape = rows.length === live.length

  return rows.map((row, index) => {
    const matched = byGoal[index] ?? (sameShape ? claim(taskIndex.get(index), c => ours(row, c)) : undefined)

    return matched ? rowOfChild(matched, row) : row
  })
}

/**
 * The pruned outcomes that belong to this call, and only those: its delegation
 * id (async units included) or the delegate fallback's rows for this tool call.
 * A call with neither (a refused call, a foreground call whose result has not
 * landed) gets none, so an earlier call's finished child can never settle one
 * of its rows by sharing a goal string.
 */
export function settledOutcomesForCall(
  settled: readonly SettledSubagentOutcome[],
  rows: readonly DelegateRow[],
  toolCallId = ''
): SettledSubagentOutcome[] {
  const keys = new Set(rows.map(row => row.delegationId ?? '').filter(Boolean))

  if (toolCallId) {
    keys.add(`delegate-tool:${toolCallId}:`)
  }

  return keys.size ? settled.filter(item => keys.has(subagentCallKey(item))) : []
}

const outcomeRows = new WeakMap<DelegateRow, DelegateRow>()

function rowWithOutcome(row: DelegateRow, status: DelegateRowStatus): DelegateRow {
  const known = outcomeRows.get(row)

  if (known?.status === status) {
    return known
  }

  const value = { ...row, status }
  outcomeRows.set(row, value)

  return value
}

/**
 * Settle the parked rows of a background call from the durable outcomes the
 * session's `subagent.list` reported, after a renderer reload lost the live
 * children. Exact keys only: the row's own delegation id (async units of the
 * call included) and its task index. Only a row still waiting after the
 * live/settled join changes (`dispatched`, or a `queued` child the roster no
 * longer lists but kept while a sibling of its call runs): a terminal durable
 * outcome is newer than any wait. Only its status changes: an outcome carries
 * no goal, summary or session, so nothing is borrowed from another row.
 */
export function applyDelegationOutcomes(
  rows: readonly DelegateRow[],
  outcomes: readonly DelegationTaskOutcome[]
): DelegateRow[] {
  if (outcomes.length === 0) {
    return [...rows]
  }

  return rows.map((row, index) => {
    if ((row.status !== 'dispatched' && row.status !== 'queued') || !row.delegationId) {
      return row
    }

    const outcome = outcomes.find(
      item => item.taskIndex === index && sameDelegation(item.delegationId, row.delegationId!)
    )

    return outcome ? rowWithOutcome(row, outcome.status) : row
  })
}

const helperRows = new WeakMap<DelegateChild, DelegateRow>()

function helperRow(child: DelegateChild, parentId: string, depth: number): DelegateRow {
  const known = helperRows.get(child)

  if (known?.helper?.depth === depth && known.helper.parentId === parentId) {
    return known
  }

  const row = { ...fromSubagent(child, child.id, child.goal), helper: { depth, parentId } }
  helperRows.set(child, row)

  return row
}

/**
 * A continued agent keeps its id, so one id can name several runs, each in its
 * own call's card. A helper belongs to the run it was started in: at or after
 * that run's start, and before the same agent's next one.
 */
function startedInRun(helper: DelegateChild, run: DelegateRow, children: readonly DelegateChild[]): boolean {
  const start = run.trace?.startedAt

  if (start === undefined || helper.startedAt < start) {
    return false
  }

  return !children.some(other => {
    const next = other.id === run.id ? traceOfChild(other)?.startedAt : undefined

    return next !== undefined && next > start && next <= helper.startedAt
  })
}

/** The call's rows, each followed by the agents it started itself, and theirs. */
export function withHelperRows(rows: readonly DelegateRow[], children: readonly DelegateChild[]): DelegateRow[] {
  const byParent = new Map<string, DelegateChild[]>()

  for (const child of children) {
    if (child.parentId) {
      byParent.set(child.parentId, [...(byParent.get(child.parentId) ?? []), child])
    }
  }

  if (byParent.size === 0) {
    return [...rows]
  }

  const own = new Set(rows.map(row => row.id))
  const out: DelegateRow[] = []

  const add = (row: DelegateRow, depth: number) => {
    out.push(row)

    // A helper can be continued too: its newest run stands for it, in its first run's place.
    const helpers = new Map<string, DelegateChild>()

    for (const child of byParent.get(row.id) ?? []) {
      const known = helpers.get(child.id)

      if (!own.has(child.id) && !(known && known.startedAt >= child.startedAt) && startedInRun(child, row, children)) {
        helpers.set(child.id, child)
      }
    }

    for (const child of helpers.values()) {
      own.add(child.id)
      add(helperRow(child, row.id, depth + 1), depth + 1)
    }
  }

  rows.forEach(row => add(row, 0))

  return out
}

/** Only a running child ticks: a queued one has not started, so it shows no live mark or timer. */
export const isDelegateRowLive = (status: DelegateRowStatus): boolean => status === 'running'

export interface DelegateProgress {
  /** Stopped, or never started. */
  cancelled: number
  done: number
  running: number
  total: number
  waiting: number
}

/**
 * Where one call's fan-out stands, read off its merged rows: every task of the
 * call is exactly one row, whichever completion unit (`group`) reports it, so
 * the counts cover the whole call and a replayed completion (a reconnect
 * re-delivering `subagent.complete`) re-settles a row instead of adding one.
 * `waiting` is a child with nothing live behind it yet: not started, or parked
 * in a reloaded transcript.
 */
export function delegateProgress(rows: readonly DelegateRow[]): DelegateProgress {
  const progress: DelegateProgress = { cancelled: 0, done: 0, running: 0, total: rows.length, waiting: 0 }

  for (const row of rows) {
    if (row.status === 'running') {
      progress.running += 1
    } else if (row.status === 'queued' || row.status === 'dispatched') {
      progress.waiting += 1
    } else if (row.status === 'interrupted') {
      progress.cancelled += 1
    } else {
      progress.done += 1
    }
  }

  return progress
}
