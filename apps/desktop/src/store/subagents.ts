import { clipUnits } from '@hermes/shared/text-clip'
import { atom } from 'nanostores'

import { capitalize } from '@/lib/text'

export type SubagentStatus = 'completed' | 'failed' | 'interrupted' | 'queued' | 'running'
export type SubagentStreamKind = 'progress' | 'summary' | 'thinking' | 'tool'

export interface SubagentStreamEntry {
  at: number
  isError?: boolean
  kind: SubagentStreamKind
  text: string
}

/** One tool call, as the live trace draws it. */
export interface SubagentStep {
  at: number
  tool: string
}

export interface SubagentProgress {
  id: string
  parentId: null | string
  goal: string
  /** The child's own stored session id — lets UIs open its session window. */
  sessionId?: string
  /** Batch (delegation) id — exact grouping key for one fan-out's workers,
   *  so concurrent/nested batches never merge into one group. */
  delegationId?: string
  model?: string
  status: SubagentStatus
  taskCount: number
  taskIndex: number
  startedAt: number
  updatedAt: number
  durationSeconds?: number
  inputTokens?: number
  outputTokens?: number
  toolCount?: number
  filesRead: string[]
  filesWritten: string[]
  stream: SubagentStreamEntry[]
  /** When this app last had evidence of work: a live event, or a roster whose tool count rose. Absent: it cannot tell. */
  heardAt?: number
  /** Every recent tool call. Apart from `stream`, whose few entries are shared with thoughts and progress lines. */
  steps?: SubagentStep[]
  summary?: string
  /** Active tool while running — cleared on terminal status. */
  currentTool?: string
}

export interface SubagentNode extends SubagentProgress {
  children: SubagentNode[]
}

export type SubagentPayload = Record<string, unknown>

const TERMINAL: ReadonlySet<SubagentStatus> = new Set(['completed', 'failed', 'interrupted'])
const MAX_STREAM = 24
const MAX_STEPS = 256
const SETTLED_SUMMARY_MAX = 2_000
const PREVIEW_MAX = 220
const TOOL_PREVIEW_MAX = 96

export const $subagentsBySession = atom<Record<string, SubagentProgress[]>>({})

/** How one pruned child ended: what its delegate card row needs, nothing more. */
export type SettledSubagentOutcome = Pick<
  SubagentProgress,
  | 'delegationId'
  | 'durationSeconds'
  | 'goal'
  | 'heardAt'
  | 'id'
  | 'model'
  | 'parentId'
  | 'sessionId'
  | 'startedAt'
  | 'status'
  | 'steps'
  | 'summary'
  | 'taskIndex'
  | 'updatedAt'
> & { stream: SubagentStreamEntry[] }

/**
 * Children that settled and were then pruned from the live list (a turn
 * boundary, Stop). The list is a display of what is running; a delegate card
 * still has to say how its finished children ended, so a compact outcome is
 * kept here until the session itself is cleared.
 *
 * Only children that name their call are kept (a delegation id, or the
 * delegate fallback's tool-call id prefix): a card reads just its own call's
 * outcomes, so an unscoped child could only ever be matched by goal into some
 * other call. The bound is whole calls, oldest first, so a large fan-out never
 * loses some of its outcomes and reads as still waiting.
 */
export const $settledSubagentsBySession = atom<Record<string, SettledSubagentOutcome[]>>({})

// A call is kept while it is among the newest MAX_HISTORY_CALLS calls OR the
// newest MAX_HISTORY_TASKS tasks: many one-child calls are covered as far back
// as a few big fan-outs (the backend's outcome read is 512 unit rows), and a
// big call is never kept in part.
const MAX_HISTORY_CALLS = 32
const MAX_HISTORY_TASKS = 512

/** `items` minus its oldest whole calls past the history bound; order kept. */
function keepRecentCalls<T>(items: readonly T[], callOf: (item: T) => string): T[] {
  // Newest call first (by its latest item), with its task count.
  const sizes = new Map<string, number>()

  for (let index = items.length - 1; index >= 0; index -= 1) {
    const call = callOf(items[index])
    sizes.set(call, (sizes.get(call) ?? 0) + 1)
  }

  const kept = new Set<string>()
  let tasks = 0

  for (const [call, size] of sizes) {
    tasks += size

    if (kept.size >= MAX_HISTORY_CALLS && tasks > MAX_HISTORY_TASKS) {
      break
    }

    kept.add(call)
  }

  return kept.size === sizes.size ? [...items] : items.filter(item => kept.has(callOf(item)))
}

/** The call a child belongs to; async units of one call (`…-1`, `…-2`) share it. */
export const subagentCallKey = (item: Pick<SubagentProgress, 'delegationId' | 'id'>): string => {
  if (item.delegationId) {
    return item.delegationId.replace(/-\d+$/, '')
  }

  return item.id.startsWith('delegate-tool:') ? item.id.slice(0, item.id.lastIndexOf(':') + 1) : ''
}

// Live events identify the call, durable failures may identify a split delivery unit. Both
// carry the original task index, including when several tasks share a unit.
const delegationTaskId = (delegationId: string, taskIndex: number) =>
  `delegation:${subagentCallKey({ delegationId, id: '' })}:${taskIndex}`

const settledOutcome = (item: SubagentProgress): SettledSubagentOutcome => ({
  delegationId: item.delegationId,
  durationSeconds: item.durationSeconds,
  goal: item.goal,
  heardAt: item.heardAt,
  id: item.id,
  model: item.model,
  parentId: item.parentId,
  sessionId: item.sessionId,
  startedAt: item.startedAt,
  status: item.status,
  steps: item.steps,
  stream: item.stream.slice(-1),
  // The row reads its first line only; the full answer is the chat's.
  summary: item.summary?.slice(0, SETTLED_SUMMARY_MAX),
  taskIndex: item.taskIndex,
  updatedAt: item.updatedAt
})

// A continued run reuses its subagent_id under a new delegation_id; each run settles separately.
const settledRun = (item: Pick<SubagentProgress, 'delegationId' | 'id'>) => `${item.id}\0${item.delegationId ?? ''}`

function keepSettled(sid: string, dropped: readonly SubagentProgress[]) {
  const scoped = dropped.filter(item => subagentCallKey(item))

  if (!scoped.length) {
    return
  }

  const map = $settledSubagentsBySession.get()
  const runs = new Set(scoped.map(settledRun))
  const merged = [...(map[sid] ?? []).filter(item => !runs.has(settledRun(item))), ...scoped.map(settledOutcome)]

  $settledSubagentsBySession.set({ ...map, [sid]: keepRecentCalls(merged, subagentCallKey) })
}

// A turn prunes display rows, not child runs. Keep retired batch keys
// ((subagent_id, delegation_id) plus bare id for legacy frames) with the
// session's current list so late starts/rosters from finished runs cannot
// recreate completed work while still letting continued runs reuse subagent_id.
// Clearing the session (or resetting the store) releases this history too.
const retiredSubagents = new WeakMap<SubagentProgress[], Set<string>>()

const listHeardAt = new WeakMap<SubagentProgress[], number>()

/** Newest event time a session's subagent list speaks for, including children pruned from it. */
export function subagentListHeardAt(items: SubagentProgress[]): number {
  let at = listHeardAt.get(items) ?? 0

  for (const item of items) {
    at = Math.max(at, item.updatedAt || 0)
  }

  return at
}

const runMeta = new WeakMap<SubagentProgress, { serverAt?: number; unstarted?: boolean }>()
const runKey = (id: string, delegationId: string) => `${id}\0run:${delegationId}`

const isRetired = (retired: Set<string> | undefined, id: string, delegationId: string, active: boolean) =>
  !!retired && !!id && (delegationId ? retired.has(runKey(id, delegationId)) : !active && retired.has(`${id}\0bare`))

// Older gateways emit spawn_requested before stamping delegation_id, so a nested child
// briefly inherits its parent's id; timed lists also supersede live-only rows.
const canSupersedeActive = (
  prev: SubagentProgress,
  eventType: string,
  rawAt: number | undefined,
  meta: { serverAt?: number; unstarted?: boolean } | undefined
) =>
  (!!meta?.unstarted && prev.parentId !== null && (eventType === '' || eventType === 'subagent.start')) ||
  (eventType === '' && rawAt !== undefined && (meta?.serverAt === undefined || rawAt > meta.serverAt))

function runAction(
  prev: SubagentProgress | undefined,
  payload: SubagentPayload,
  delegationId: string,
  eventType: string
) {
  if (!prev) {
    return 'keep'
  }
  const live = !TERMINAL.has(asStatus(payload.status, eventType === 'subagent.complete'))
  const rawAt = eventType === '' ? num(payload.started_at) : undefined
  const meta = runMeta.get(prev)
  const sameOrUntagged = !delegationId || delegationId === prev.delegationId
  if (TERMINAL.has(prev.status)) {
    return sameOrUntagged || !live || (rawAt !== undefined && meta?.serverAt !== undefined && rawAt < meta.serverAt)
      ? 'drop'
      : 'supersede'
  }
  if (sameOrUntagged || !prev.delegationId) {
    return 'keep'
  }
  return live && canSupersedeActive(prev, eventType, rawAt, meta) ? 'supersede' : 'drop'
}

function setSessionSubagents(
  sid: string,
  previous: SubagentProgress[],
  next: SubagentProgress[],
  retiredRuns?: string[]
) {
  const retired = retiredSubagents.get(previous) ?? new Set<string>()

  for (const item of previous) {
    if (TERMINAL.has(item.status)) {
      retired.add(`${item.id}\0bare`)
      if (item.delegationId) {
        retired.add(runKey(item.id, item.delegationId))
        retired.add(delegationTaskId(item.delegationId, item.taskIndex))
      }
    }
  }
  retiredRuns?.forEach(key => retired.add(key))

  if (retired.size) {
    retiredSubagents.set(next, retired)
  }

  const nextRuns = new Set(next.map(settledRun))
  keepSettled(
    sid,
    previous.filter(item => TERMINAL.has(item.status) && !nextRuns.has(settledRun(item)))
  )

  // Pruning finished children must not erase when we last heard from them, or an
  // older roster read listing them would read as newer and resurrect their count.
  const heardAt = subagentListHeardAt(previous)

  if (heardAt > 0) {
    listHeardAt.set(next, heardAt)
  }

  $subagentsBySession.set({ ...$subagentsBySession.get(), [sid]: next })
}

const hasSubagentsForSession = (map: Record<string, SubagentProgress[]>, sid: string): boolean =>
  Object.hasOwn(map, sid)

const getSubagentsForSession = (map: Record<string, SubagentProgress[]>, sid: string): SubagentProgress[] | undefined =>
  hasSubagentsForSession(map, sid) ? map[sid] : undefined

const isStr = (v: unknown): v is string => typeof v === 'string'
const str = (v: unknown) => (isStr(v) ? v : '')
const num = (v: unknown) => (typeof v === 'number' && Number.isFinite(v) ? v : undefined)
const strList = (v: unknown) => (Array.isArray(v) ? v.filter(isStr) : [])

const asStatus = (v: unknown, terminalEvent = false): SubagentStatus => {
  if (v === 'completed' || v === 'failed' || v === 'interrupted') {
    return v
  }

  if (v === 'timeout' || v === 'error') {
    return 'failed'
  }

  if (v === 'cancelled' || v === 'canceled') {
    return 'interrupted'
  }

  // Fail closed on completion: a subagent.complete event is terminal by
  // definition, so an unrecognized (or still-active 'queued'/'running')
  // status must render as a failure rather than leave a dead row spinning
  // as 'running' forever. Live events keep the lenient fallback.
  if (terminalEvent) {
    return 'failed'
  }

  return v === 'queued' ? v : 'running'
}

const compact = (text: string, max = PREVIEW_MAX) => {
  const line = text.replace(/\s+/g, ' ').trim()

  if (!line) {
    return ''
  }

  return line.length > max ? `${clipUnits(line, max - 1)}…` : line
}

const toolLabel = (name: string) => name.split('_').filter(Boolean).map(capitalize).join(' ') || name

const formatTool = (name: string, preview = '') => {
  const snippet = compact(preview, TOOL_PREVIEW_MAX)

  return snippet ? `${toolLabel(name)}("${snippet}")` : toolLabel(name)
}

interface TailEntry {
  isError?: boolean
  preview?: string
  tool?: string
}

const asTail = (v: unknown): TailEntry[] =>
  Array.isArray(v)
    ? v
        .filter((item): item is Record<string, unknown> => !!item && typeof item === 'object')
        .map(item => ({
          isError: item.is_error === true,
          preview: str(item.preview) || undefined,
          tool: str(item.tool) || undefined
        }))
    : []

const idOf = (p: SubagentPayload) =>
  str(p.subagent_id) || `${str(p.parent_id) || 'root'}:${num(p.task_index) ?? 0}:${str(p.goal)}`

const appendStream = (stream: SubagentStreamEntry[], entry: SubagentStreamEntry) => {
  const last = stream.at(-1)

  if (last?.kind === entry.kind && last.text === entry.text && last.isError === entry.isError) {
    return stream
  }

  return [...stream, entry].slice(-MAX_STREAM)
}

// The backend sends no summary on a hard child timeout (only a preview like
// "Timed out after 612.3s" + duration_seconds). Synthesize it so the terminal
// row explains why it failed instead of rendering as a bare failure.
const timeoutSummary = (payload: SubagentPayload): string => {
  const seconds = num(payload.duration_seconds)

  return str(payload.status) === 'timeout' ? `Timed out after ${seconds ?? '?'}s` : ''
}

function streamFromPayload(
  payload: SubagentPayload,
  status: SubagentStatus,
  eventType: string,
  at: number
): SubagentStreamEntry[] {
  const out: SubagentStreamEntry[] = []
  const tool = str(payload.tool_name)
  const preview = str(payload.tool_preview) || str(payload.text)
  const text = compact(str(payload.text) || preview)

  for (const tail of asTail(payload.output_tail)) {
    const line = tail.tool ? formatTool(tail.tool, tail.preview ?? '') : compact(tail.preview ?? '')

    if (line) {
      out.push({ at, isError: tail.isError, kind: tail.tool ? 'tool' : 'progress', text: line })
    }
  }

  if (tool) {
    out.push({ at, isError: !!payload.error, kind: 'tool', text: formatTool(tool, preview) })
  }

  if (eventType === 'subagent.progress' && text) {
    out.push({ at, isError: !!payload.error, kind: 'progress', text })
  }

  if (eventType === 'subagent.thinking' && text) {
    out.push({ at, kind: 'thinking', text })
  }

  const summary = compact(str(payload.summary) || str(payload.text) || timeoutSummary(payload))

  if (TERMINAL.has(status) && summary) {
    out.push({ at, isError: status === 'failed', kind: 'summary', text: summary })
  }

  return out
}

/** Only a live `subagent.tool` frame is a call being made now; rosters and replays name past ones. */
const stepsAfter = (steps: SubagentStep[] | undefined, tool: string, eventType: string, at: number) =>
  tool && eventType === 'subagent.tool' ? [...(steps ?? []), { at, tool }].slice(-MAX_STEPS) : steps

function progressStatus(payload: SubagentPayload, prev: SubagentProgress | undefined, eventType: string) {
  // A queued announcement replayed after start must not move a child back to waiting.
  return eventType === 'subagent.spawn_requested'
    ? (prev?.status ?? 'queued')
    : asStatus(payload.status, eventType === 'subagent.complete')
}

type ProgressUsage = Pick<
  SubagentProgress,
  'durationSeconds' | 'inputTokens' | 'outputTokens' | 'toolCount'
>

/** Usage counters: a frame's value when it carries one, else the previous frame's. */
function progressUsage(payload: SubagentPayload, prev: SubagentProgress | undefined): ProgressUsage {
  return {
    durationSeconds: num(payload.duration_seconds) ?? prev?.durationSeconds,
    inputTokens: num(payload.input_tokens) ?? prev?.inputTokens,
    outputTokens: num(payload.output_tokens) ?? prev?.outputTokens,
    toolCount: num(payload.tool_count) ?? prev?.toolCount
  }
}

/** A child's clock starts when it leaves the queue: time spent waiting to start is not time it ran. */
function progressStartedAt(prev: SubagentProgress | undefined, status: SubagentStatus, at: number): number {
  return prev && !(prev.status === 'queued' && status !== 'queued') ? prev.startedAt : at
}

/** A stand-in row (`delegate-tool:…`) hears nothing of its child's work. */
const heardNow = (id: string, at: number) => (id.startsWith('delegate-tool:') ? undefined : at)

function toProgress(
  payload: SubagentPayload,
  prev: SubagentProgress | undefined,
  eventType = '',
  runPrev?: SubagentProgress
): SubagentProgress {
  const at = Date.now()
  const id = prev?.id ?? idOf(payload)
  const status = progressStatus(payload, runPrev, eventType)
  const tool = str(payload.tool_name)
  const stream = streamFromPayload(payload, status, eventType, at).reduce(appendStream, runPrev?.stream ?? [])
  const filesRead = strList(payload.files_read)
  const filesWritten = strList(payload.files_written)
  const steps = stepsAfter(runPrev?.steps, tool, eventType, at)

  return {
    id,
    parentId: str(payload.parent_id) || prev?.parentId || null,
    goal: str(payload.goal) || prev?.goal || 'Subagent',
    sessionId: str(payload.child_session_id) || prev?.sessionId,
    delegationId: str(payload.delegation_id) || runPrev?.delegationId,
    model: str(payload.model) || prev?.model,
    status,
    taskCount: num(payload.task_count) ?? runPrev?.taskCount ?? 1,
    // An older roster with no index must not claim task zero before the goal fallback.
    taskIndex: num(payload.task_index) ?? runPrev?.taskIndex ?? -1,
    startedAt: progressStartedAt(runPrev, status, at),
    updatedAt: at,
    heardAt: heardNow(id, at),
    ...progressUsage(payload, runPrev),
    filesRead: filesRead.length ? filesRead : (runPrev?.filesRead ?? []),
    filesWritten: filesWritten.length ? filesWritten : (runPrev?.filesWritten ?? []),
    stream,
    steps,
    summary: str(payload.summary) || timeoutSummary(payload) || runPrev?.summary || undefined,
    currentTool: TERMINAL.has(status) ? undefined : tool || runPrev?.currentTool
  }
}

/** What a roster tells of a child's work. It gives no time for the last call, which is known only to lie
 *  before the first roster that counts it. */
function applyRosterEvidence(projected: SubagentProgress, runPrev: SubagentProgress | undefined, lastTool: string) {
  const advanced = (projected.toolCount ?? 0) > (runPrev?.toolCount ?? 0)

  if (!advanced && runPrev?.heardAt) {
    projected.heardAt = runPrev.heardAt
  }

  // The last tool is not a currently executing call. Seed cold activity and calls missed
  // while away; a repeated snapshot must not append over newer live text.
  if (lastTool && (advanced || !projected.stream.length)) {
    projected.stream = appendStream(projected.stream, { at: projected.updatedAt, kind: 'tool', text: formatTool(lastTool) })
  }
}

function projectSnapshotChild(
  payload: SubagentPayload,
  prev: SubagentProgress | undefined,
  superseded: boolean,
  retiredRuns: string[]
) {
  const runPrev = superseded ? undefined : prev
  const rawAt = num(payload.started_at)
  const projected = toProgress(payload, prev, '', runPrev)
  projected.startedAt = (rawAt ?? 0) * 1000 || runPrev?.startedAt || projected.startedAt
  projected.updatedAt = runPrev?.updatedAt ?? projected.startedAt

  applyRosterEvidence(projected, runPrev, str(payload.last_tool))

  const stored = prev && JSON.stringify(prev) === JSON.stringify(projected) ? prev : projected
  const serverAt = rawAt ?? (runPrev && runMeta.get(runPrev)?.serverAt)
  if (serverAt !== undefined) {
    runMeta.set(stored, { serverAt })
  } else {
    runMeta.delete(stored)
  }
  if (superseded && prev?.delegationId && !runMeta.get(prev)?.unstarted) {
    retiredRuns.push(runKey(prev.id, prev.delegationId))
  }
  return stored
}

function appendFailedDelegations(
  next: SubagentProgress[],
  failedDelegations: SubagentPayload[],
  retired: Set<string> | undefined
) {
  const covered = new Set<string>()
  for (const item of next) {
    covered.add(item.id)
    if (item.delegationId) {
      covered.add(delegationTaskId(item.delegationId, item.taskIndex))
    }
  }

  for (const payload of failedDelegations) {
    const delegationId = str(payload.delegation_id)
    const id = delegationTaskId(delegationId, num(payload.task_index) ?? 0)

    if (!delegationId || retired?.has(id) || covered.has(id)) {
      continue
    }

    covered.add(id)
    const at = (num(payload.completed_at) ?? 0) * 1000 || Date.now()
    const startedAt = (num(payload.dispatched_at) ?? 0) * 1000 || at

    next.push({
      ...toProgress({ ...payload, subagent_id: id, summary: str(payload.error) }, undefined, 'subagent.complete'),
      durationSeconds: Math.max(0, Math.round((at - startedAt) / 1000)),
      id,
      startedAt,
      updatedAt: at
    })
  }
}

/** Reconcile a scoped, race-checked snapshot without replacing stream history.
 *  `failedDelegations` are durable failed tasks the live roster no longer holds
 *  (ended, or a renderer reload dropped them): they land as terminal failed rows
 *  unless a live row already covers that task or a turn already retired it. */
export function reconcileSubagentSnapshot(
  sid: string,
  children: SubagentPayload[],
  failedDelegations: SubagentPayload[] = []
) {
  const map = $subagentsBySession.get()
  const previous = getSubagentsForSession(map, sid) ?? []
  const ids = new Set(children.map(p => str(p.subagent_id)).filter(Boolean))
  // A roster may list only admitted children. A waiting child it omits is
  // still waiting while its own call has a child on the roster; once none
  // does, the call is over and the leftover row is stale.
  const liveCalls = new Set(children.map(p => subagentCallKey({ delegationId: str(p.delegation_id), id: '' })))
  const next = previous.filter(
    item =>
      TERMINAL.has(item.status) ||
      ids.has(item.id) ||
      (item.status === 'queued' && !!item.delegationId && liveCalls.has(subagentCallKey(item)))
  )

  const retired = retiredSubagents.get(previous)
  const retiredRuns: string[] = []

  for (const payload of children) {
    const id = str(payload.subagent_id)
    const delegationId = str(payload.delegation_id)
    const index = next.findIndex(item => item.id === id)
    const prev = next[index]

    if (!id || isRetired(retired, id, delegationId, !!prev && !TERMINAL.has(prev.status))) {
      continue
    }

    const action = runAction(prev, payload, delegationId, '')

    if (action === 'drop') {
      continue
    }

    const projected = projectSnapshotChild(payload, prev, action === 'supersede', retiredRuns)

    if (index < 0) {
      next.push(projected)
    } else {
      next[index] = projected
    }
  }

  if (failedDelegations.length) {
    appendFailedDelegations(next, failedDelegations, retired)
  }

  if (next.length !== previous.length || next.some((item, index) => item !== previous[index])) {
    setSessionSubagents(sid, previous, next, retiredRuns)
  }
}

/** How one task of a background call ended, as `subagent.list` `outcomes` report it: status only. */
export interface DelegationTaskOutcome {
  delegationId: string
  status: SubagentStatus
  taskIndex: number
}

/**
 * Terminal task outcomes the durable store still knows after the live roster
 * (and a renderer reload) forgot the children. They carry no goal or summary,
 * so a delegate card uses them only to settle a row of the exact call and task
 * that nothing live describes. Bounded like the settled store: whole calls,
 * oldest first.
 */
export const $delegationOutcomesBySession = atom<Record<string, DelegationTaskOutcome[]>>({})

// Only a terminal report settles a row; a running/queued/unknown-empty one leaves it parked.
const outcomeStatus = (v: unknown): SubagentStatus | undefined => {
  const status = str(v).toLowerCase()

  if (!status || status === 'running' || status === 'queued' || status === 'dispatched') {
    return undefined
  }

  return status === 'ok' ? 'completed' : asStatus(status, true)
}

const outcomeCall = (item: DelegationTaskOutcome) => subagentCallKey({ delegationId: item.delegationId, id: '' })

export function recordDelegationOutcomes(sid: string, payloads: readonly SubagentPayload[]) {
  const incoming: DelegationTaskOutcome[] = []

  for (const payload of payloads) {
    const delegationId = str(payload?.delegation_id)
    const taskIndex = num(payload?.task_index)
    const status = outcomeStatus(payload?.status)

    if (delegationId && taskIndex !== undefined && taskIndex >= 0 && status) {
      incoming.push({ delegationId, status, taskIndex })
    }
  }

  if (!incoming.length) {
    return
  }

  // `subagent.list` lists outcomes oldest first, so the newest calls sit last,
  // where keepRecentCalls looks for them.
  const key = (item: DelegationTaskOutcome) => `${item.delegationId}\u0000${item.taskIndex}`
  const map = $delegationOutcomesBySession.get()
  const fresh = new Set(incoming.map(key))
  const merged = [...(map[sid] ?? []).filter(item => !fresh.has(key(item))), ...incoming]
  const next = keepRecentCalls(merged, outcomeCall)

  if (JSON.stringify(next) !== JSON.stringify(map[sid] ?? [])) {
    $delegationOutcomesBySession.set({ ...map, [sid]: next })
  }
}

export function clearSessionSubagents(sid: string) {
  const outcomes = $delegationOutcomesBySession.get()

  if (Object.hasOwn(outcomes, sid)) {
    const { [sid]: _outcomes, ...outcomesRest } = outcomes
    $delegationOutcomesBySession.set(outcomesRest)
  }

  const map = $subagentsBySession.get()

  if (!hasSubagentsForSession(map, sid)) {
    return
  }

  const { [sid]: _drop, ...rest } = map
  $subagentsBySession.set(rest)
  const { [sid]: _settled, ...settledRest } = $settledSubagentsBySession.get()
  $settledSubagentsBySession.set(settledRest)
}

/**
 * Prune terminal-status subagent rows for a session, leaving running/queued
 * entries untouched. Used at the `message.start` boundary in the desktop
 * message-stream hook so that the *previous* turn's finished rows get flushed
 * from the display while background subagents that outlived the spawning turn
 * remain visible (and still accept late progress/complete events).
 *
 * Also what the Stop action uses: Stop ends the turn, not the background
 * subagents it spawned. Distinct from `clearSessionSubagents` (drops every row) and from
 * `pruneDelegateFallbackSubagents` (which filters by id prefix to remove
 * placeholder rows once the real native event arrives).
 */
export function pruneFinishedSessionSubagents(sid: string) {
  const map = $subagentsBySession.get()
  const list = getSubagentsForSession(map, sid)

  if (!list?.length) {
    return
  }

  const next = list.filter(item => item.status === 'running' || item.status === 'queued')

  if (next.length === list.length) {
    return
  }

  setSessionSubagents(sid, list, next)
}

export function pruneDelegateFallbackSubagents(sid: string, toolId?: string) {
  const map = $subagentsBySession.get()
  const list = getSubagentsForSession(map, sid)

  if (!list?.length) {
    return
  }

  const call = toolId ? `delegate-tool:${toolId}:` : null
  const next = list.filter(item => !item.id.startsWith('delegate-tool:') || (call && subagentCallKey(item) !== call))

  if (next.length === list.length) {
    return
  }

  setSessionSubagents(sid, list, next)
}

// A refresh can beat the native completion to the renderer. A durable failure is already
// terminal, even if a later event uses the child's real id instead of the snapshot id.
function snapshotAlreadySettled(
  list: SubagentProgress[],
  retired: Set<string> | undefined,
  delegationId: string,
  taskIndex: number | undefined
) {
  if (!delegationId || taskIndex === undefined || taskIndex < 0) {
    return false
  }
  const taskId = delegationTaskId(delegationId, taskIndex)
  return retired?.has(taskId) || list.some(item => item.id === taskId)
}

export function upsertSubagent(sid: string, payload: SubagentPayload, createIfMissing = true, eventType?: string) {
  const map = $subagentsBySession.get()
  const list = getSubagentsForSession(map, sid) ?? []
  const id = idOf(payload)
  const delegationId = str(payload.delegation_id)
  const idx = list.findIndex(item => item.id === id)
  const prev = idx >= 0 ? list[idx] : undefined
  const retired = retiredSubagents.get(list)

  if (isRetired(retired, id, delegationId, !!prev && !TERMINAL.has(prev.status)) || (idx < 0 && !createIfMissing)) {
    return
  }

  if (!prev && snapshotAlreadySettled(list, retired, delegationId, num(payload.task_index))) {
    return
  }

  const action = runAction(prev, payload, delegationId, eventType ?? '')

  if (action === 'drop') {
    return
  }

  const runPrev = action === 'supersede' ? undefined : prev
  const next = toProgress(payload, prev, eventType, runPrev)
  const prevMeta = runPrev && runMeta.get(runPrev)
  const unstarted = eventType === 'subagent.spawn_requested' && (!runPrev || !!prevMeta?.unstarted)
  if (prevMeta?.serverAt !== undefined || unstarted) {
    runMeta.set(next, { serverAt: prevMeta?.serverAt, unstarted })
  }
  const nextList = idx >= 0 ? list.map(item => (item.id === id ? next : item)) : [...list, next]

  setSessionSubagents(sid, list, nextList)
}

// Statuses that end a subagent run. The store's asStatus normalizes the last
// three to failed/interrupted, so the event path treats them as terminal too.
const SUBAGENT_TERMINAL_STATUSES = new Set([
  'completed',
  'failed',
  'interrupted',
  'timeout',
  'error',
  'cancelled',
  'canceled'
])

/** True only for a `subagent.complete` carrying a status that ends the run —
 *  the one event the interrupted-session guard in the message-stream must let
 *  through (#75505). */
export const isTerminalSubagentCompletion = (
  eventType: string,
  payload: Record<string, unknown> | undefined | null
): boolean =>
  eventType === 'subagent.complete' &&
  SUBAGENT_TERMINAL_STATUSES.has(typeof payload?.status === 'string' ? payload.status : '')

export function buildSubagentTree(items: readonly SubagentProgress[]): SubagentNode[] {
  const nodes = new Map<string, SubagentNode>()

  for (const item of items) {
    nodes.set(item.id, { ...item, children: [] })
  }

  const roots: SubagentNode[] = []

  for (const node of nodes.values()) {
    const parent = node.parentId ? nodes.get(node.parentId) : null

    if (parent) {
      parent.children.push(node)
    } else {
      roots.push(node)
    }
  }

  const sort = (a: SubagentNode, b: SubagentNode) =>
    a.startedAt - b.startedAt || a.taskIndex - b.taskIndex || a.goal.localeCompare(b.goal)

  const walk = (node: SubagentNode) => node.children.sort(sort).forEach(walk)
  roots.sort(sort).forEach(walk)

  return roots
}

export const activeSubagentCount = (items: readonly SubagentProgress[]) =>
  items.filter(item => item.status === 'queued' || item.status === 'running').length

/** Spawn-tree panel scope (#75505): running/queued rows from EVERY session —
 *  cross-session visibility is the point, a background session's live work
 *  must stay visible — but terminal rows only for the session the user is in.
 *  The status-bar indicator counts the same way, so the count and the tree it
 *  opens can never disagree, while finished history from inactive sessions
 *  stops accumulating forever. */
export const subagentsForPanel = (
  bySession: Record<string, SubagentProgress[]>,
  activeSessionId: string | null
): SubagentProgress[] =>
  Object.entries(bySession).flatMap(([sid, items]) =>
    sid === activeSessionId ? items : items.filter(item => item.status === 'running' || item.status === 'queued')
  )

export const failedSubagentCount = (items: readonly SubagentProgress[]) =>
  items.filter(item => item.status === 'failed' || item.status === 'interrupted').length

/** Flatten every session's subagents — the scope the Spawn-tree panel and the
 *  status-bar indicator must agree on. */
export const allSubagents = (bySession: Record<string, SubagentProgress[]>) => Object.values(bySession).flat()
