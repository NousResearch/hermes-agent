import { atom, computed } from 'nanostores'

import { translateNow } from '@/i18n'
import { stableArray } from '@/lib/stable-array'
import { type TodoItem, type TodoStatus, todoTree } from '@/lib/todos'

import {
  $backgroundSettledAtByRuntime,
  $heldBackgroundByStoredId,
  hasBackgroundHold,
  type HeldBackgroundItem,
  holdBackgroundRows,
  pruneBackgroundSettled,
  recordBackgroundSettled,
  releaseBackgroundHold
} from './durable-status-holds'
import { $gateway } from './gateway'
import { $goalsBySession, type GoalStatus } from './goals'
import {
  $liveWorkRoster,
  $liveWorkRosterRoutes,
  hasAmbiguousRosterRoute,
  noteBackgroundSettledAt,
  noteEventFed,
  rosterLiveIds,
  rosterSaysIdle,
  sessionsWithHydratedProjects
} from './live-work-roster'
import { dispatchNativeNotification } from './native-notifications'
import { notifyError } from './notifications'
import { $portalProjectSessions } from './portal-projects'
import {
  isSessionGone,
  isSessionGoneForBackgroundPolling,
  markSessionGone,
  noteRuntimeAlive,
  resetBackgroundPollingGuard as resetRuntimeGoneGuard
} from './runtime-gone'
import { $sessions, lineageAliases, sessionOwnerRouteFromRow } from './session'
import { ambientRequestFor, nextSessionClock, sessionRebindCount } from './session-gone-latch'
import { sessionOwnerMatchesRoute } from './session-request-router'
import { runtimeSessionOwner } from './session-runtime-owners'
import { $sessionStates, knownOwnerForSession, requestForOwnedSession } from './session-states'
import { sameSessionOwner } from './session-tile-identity'
import { $storedIdByRuntime } from './stored-id-by-runtime'
import { $subagentsBySession, type SubagentProgress } from './subagents'
import { $todosBySession } from './todos'

export { $backgroundSettledAtByRuntime } from './durable-status-holds'
export { isSessionGone, isSessionGoneForBackgroundPolling, markSessionGone } from './runtime-gone'

/** Composer status stack feed — merged todos, subagents, background per session. */
export type StatusItemState = 'done' | 'failed' | 'running'
export type StatusItemType = 'background' | 'goal' | 'subagent' | 'todo'

export interface ComposerStatusItem {
  /** background: non-zero exit shown inline when failed. */
  exitCode?: number
  /** subagent: active tool label shown on the right. */
  currentTool?: string
  /** todo: nesting depth (0 = top-level) for indented subtask rows. */
  depth?: number
  /** goal: active | paused | waiting | done. */
  goalStatus?: GoalStatus
  id: string
  /** background process: captured stdout/stderr tail for the inline viewer. */
  output?: string
  /** background process: TCP ports its process tree is listening on. */
  ports?: number[]
  /** A durable projection row standing in for roster-reported work whose live
   *  runtime rows have not arrived yet. Placeholders are display-only: no
   *  Stop/Output/terminal action may fire with their synthetic id. */
  placeholder?: boolean
  /** subagent: its own stored session id — row click opens that session window
   *  (livestreamed by the gateway's child-session mirror). */
  sessionId?: string
  state: StatusItemState
  title: string
  /** todo: the full four-state status driving the row's checkmark glyph. */
  todoStatus?: TodoStatus
  type: StatusItemType
}

// Writable source for background work, synced from the gateway's process
// registry (`terminal(background=true)` spawns) via `process.list`.
export const $backgroundStatusBySession = atom<Record<string, ComposerStatusItem[]>>({})
// When the backend snapshot behind each list arrived: the freshness the
// live-work roster compares against. Local removals (dismiss, auto-clear) carry
// the snapshot's stamp forward; they are not new backend data.
const backgroundWrittenAt = new WeakMap<readonly ComposerStatusItem[], number>()

/** Snapshot arrival time behind a live background list, or undefined when a
 *  local event/removal owns it. Read by the durable stored-id projection so an
 *  unrelated todo/goal/subagent update never refreshes a row's freshness. */
export function backgroundSnapshotWrittenAt(items: readonly ComposerStatusItem[]): number | undefined {
  return backgroundWrittenAt.get(items)
}

const runningBackgroundRows = (items: readonly ComposerStatusItem[] | undefined): HeldBackgroundItem[] =>
  (items ?? []).filter(
    (item): item is ComposerStatusItem & { state: 'running'; type: 'background' } =>
      item.type === 'background' && item.state === 'running'
  )

const storedIdForRuntime = (runtimeId: string): string => $sessionStates.get()[runtimeId]?.storedSessionId ?? runtimeId

/** A runtime's snapshot with no RUNNING row is authoritative evidence the
 *  stored conversation has nothing left to retain. Release the matching hold. */
export function noteBackgroundSettled(
  sid: string,
  items: readonly ComposerStatusItem[],
  previousItems: readonly ComposerStatusItem[] = []
): void {
  if (!sid || items.some(item => item.state === 'running')) {
    return
  }

  const storedId = storedIdForRuntime(sid)
  const hadRunning = previousItems.some(item => item.type === 'background' && item.state === 'running')
  const held = hasBackgroundHold(storedId)

  // An idle poll for a runtime that never ran anything (and has no hold to
  // release) is not a transition; writing it would churn the map forever.
  if (!hadRunning && !held) {
    return
  }

  releaseBackgroundHold(storedId)
  recordBackgroundSettled(sid, Date.now())
}

// Keep holds in sync with the actual transitions rather than deriving them
// inside the projection, which must stay a pure read of the atoms.
$backgroundStatusBySession.listen((statusItems, previous) => {
  for (const [runtimeId, items] of Object.entries(statusItems)) {
    if (items === previous[runtimeId]) {
      continue
    }

    const running = runningBackgroundRows(items)

    if (running.length === 0) {
      // Absence here is not proof of idle (a rebind clears the runtime feed
      // before the new one reports); settle / roster reads own release.
      continue
    }

    const writtenAt = backgroundSnapshotWrittenAt(items) ?? 0
    holdBackgroundRows(storedIdForRuntime(runtimeId), running, writtenAt)
  }
})

// A runtime disappearing or changing its stored binding is exactly the rebind
// window holds exist for: capture its live rows before the mapping is gone.
$storedIdByRuntime.listen((bindings, previous) => {
  const background = $backgroundStatusBySession.get()

  for (const [runtimeId, prevStoredId] of Object.entries(previous)) {
    const stillPresent = runtimeId in bindings
    const nextStoredId = bindings[runtimeId]

    if (!stillPresent) {
      pruneBackgroundSettled(runtimeId)
    }

    if (stillPresent && nextStoredId === prevStoredId) {
      continue
    }

    const running = runningBackgroundRows(background[runtimeId])

    if (running.length > 0) {
      holdBackgroundRows(prevStoredId ?? runtimeId, running, backgroundSnapshotWrittenAt(background[runtimeId]) ?? 0)
    }
  }

  // A hold captured under a runtime id migrates once the state names its
  // stored conversation.
  for (const [runtimeId, nextStoredId] of Object.entries(bindings)) {
    if (
      (runtimeId in previous && previous[runtimeId] === nextStoredId) ||
      !nextStoredId ||
      runtimeId === nextStoredId
    ) {
      continue
    }

    const held = $heldBackgroundByStoredId.get()[runtimeId]

    if (held) {
      holdBackgroundRows(nextStoredId, held.items, held.heardAt, held.touchedAt)
      releaseBackgroundHold(runtimeId)
    }
  }
})

// Stored session ids that have at least one RUNNING background process. The
// sidebar row reads this for a hollow dot — distinct from the filled dot of an
// active LLM turn — so the user can tell at a glance "this session has
// something chugging along in the background" even when the turn is idle.
//
// $backgroundStatusBySession is keyed by RUNTIME session id (gateway events
// and process.list both speak that); the sidebar row knows only the STORED id.
// $storedIdByRuntime bridges the two without firing on streamed message deltas,
// then lineageAliases covers whichever tip of that conversation a surface holds.
let backgroundRunningIds: readonly string[] = []
export const $backgroundRunningSessionIds = computed(
  [
    $backgroundStatusBySession,
    $storedIdByRuntime,
    $sessions,
    $portalProjectSessions,
    $liveWorkRoster,
    $liveWorkRosterRoutes,
    $backgroundSettledAtByRuntime
  ],
  (bg, bindings, sessions, projectSessions, roster, routes, settledAt) => {
    const ids = new Set<string>()
    const eventFedAt = new Map<string, number>()
    const lineageRows = sessionsWithHydratedProjects(sessions, projectSessions)

    for (const [runtimeId, items] of Object.entries(bg)) {
      if (items.length === 0) {
        continue
      }

      // Same fresh-chat fallback as the working/attention projections: before a
      // conversation is persisted its runtime id is the id surfaces key on.
      const aliases = lineageAliases(bindings[runtimeId] ?? runtimeId, lineageRows)

      if (hasAmbiguousRosterRoute(aliases, routes)) {
        continue
      }

      const writtenAt = backgroundWrittenAt.get(items) ?? -Infinity
      noteEventFed(eventFedAt, aliases, writtenAt)

      if (items.some(i => i.state === 'running') && !rosterSaysIdle(roster, 'background', aliases, writtenAt, routes)) {
        for (const alias of aliases) {
          ids.add(alias)
        }
      }
    }

    noteBackgroundSettledAt(eventFedAt, settledAt, bindings, lineageRows)

    // Rows no current event feed speaks for (off screen, every row after a reload).
    for (const alias of rosterLiveIds(roster, 'background', eventFedAt, lineageRows, routes)) {
      ids.add(alias)
    }

    return (backgroundRunningIds = stableArray(backgroundRunningIds, [...ids]))
  }
)

// Rows the user X-ed away. The registry keeps finished processes around for a
// while, so without this every refresh would resurrect a dismissed row.
const dismissedBySession = new Map<string, Set<string>>()

// Finished tasks self-clear so the stack only ever holds running work. Success
// goes quick; failure lingers longer so its exit code stays readable (the output
// also lives in the transcript). A manual X still drops either at once.
const SUCCESS_LINGER_MS = 4_000
const FAILURE_LINGER_MS = 12_000
const autoClearTimers = new Map<string, Map<string, ReturnType<typeof setTimeout>>>()

function scheduleAutoDismiss(sid: string, id: string, delayMs: number) {
  let timers = autoClearTimers.get(sid)

  if (timers?.has(id)) {
    return
  }

  if (!timers) {
    timers = new Map()
    autoClearTimers.set(sid, timers)
  }

  timers.set(
    id,
    setTimeout(() => {
      autoClearTimers.get(sid)?.delete(id)
      dismissBackgroundProcess(sid, id)
    }, delayMs)
  )
}

function cancelAutoDismiss(sid: string, id: string) {
  const timers = autoClearTimers.get(sid)

  if (!timers) {
    return
  }

  const timer = timers.get(id)

  if (timer !== undefined) {
    clearTimeout(timer)
    timers.delete(id)
  }
}

function cancelAllAutoDismiss(sid: string) {
  const timers = autoClearTimers.get(sid)

  if (!timers) {
    return
  }

  for (const timer of timers.values()) {
    clearTimeout(timer)
  }

  autoClearTimers.delete(sid)
}

const subToItem = (s: SubagentProgress): ComposerStatusItem => ({
  currentTool: s.currentTool,
  id: s.id,
  sessionId: s.sessionId,
  state: 'running',
  title: s.goal,
  type: 'subagent'
})

const todoToItem = (t: TodoItem, depth: number): ComposerStatusItem => ({
  depth,
  id: `todo:${t.id}`,
  state: t.status === 'in_progress' ? 'running' : 'done',
  title: t.content,
  todoStatus: t.status,
  type: 'todo'
})

const goalToItem = (goal: { detail?: string; status: GoalStatus; title: string }): ComposerStatusItem => ({
  currentTool: goal.detail,
  goalStatus: goal.status,
  id: 'goal:standing',
  state: goal.status === 'active' || goal.status === 'waiting' ? 'running' : 'done',
  title: goal.title,
  type: 'goal'
})

// The single thing the stack reads: a typed, merged item list per session.
//
// Identity contract: this computed's inputs churn constantly during a turn (a
// subagent tick, a 5s background poll, a todo update — in ANY session), but
// the merged output for most sessions is unchanged. Rebuilding fresh arrays
// and item objects every time handed every mounted composer stack a new
// reference per recompute — cross-session churn × open tiles. Stabilize both
// levels: an unchanged session keeps its previous array (and item objects),
// and a fully-unchanged map keeps its previous reference so `computed` skips
// the notify entirely ("preserve reference identity on no-ops").
// `output` is intentionally omitted: StatusItemRow never displays it, so
// log-byte churn in `process.list` must not invalidate `$statusItemsBySession`
// or `$durableStatusItemsByStoredSession` every 5s.
export const sameStatusItem = (a: ComposerStatusItem, b: ComposerStatusItem) =>
  a.id === b.id &&
  a.type === b.type &&
  a.state === b.state &&
  a.title === b.title &&
  a.exitCode === b.exitCode &&
  a.currentTool === b.currentTool &&
  a.goalStatus === b.goalStatus &&
  a.todoStatus === b.todoStatus &&
  a.depth === b.depth &&
  a.sessionId === b.sessionId &&
  a.placeholder === b.placeholder &&
  String(a.ports ?? '') === String(b.ports ?? '')

export const stabilizeItems = (
  prev: ComposerStatusItem[] | undefined,
  next: ComposerStatusItem[]
): ComposerStatusItem[] => {
  if (!prev) {
    return next
  }

  const merged = next.map((item, i) => (prev[i] && sameStatusItem(prev[i], item) ? prev[i] : item))

  return merged.length === prev.length && merged.every((item, i) => item === prev[i]) ? prev : merged
}

let prevStatusItems: Record<string, ComposerStatusItem[]> = {}

export const $statusItemsBySession = computed(
  [$goalsBySession, $subagentsBySession, $backgroundStatusBySession, $todosBySession],
  (goals, subs, background, todos) => {
    const out: Record<string, ComposerStatusItem[]> = {}

    const push = (sid: string, items: ComposerStatusItem[]) => {
      if (items.length > 0) {
        out[sid] = out[sid] ? [...out[sid], ...items] : items
      }
    }

    for (const [sid, list] of Object.entries(todos)) {
      push(
        sid,
        todoTree(list).map(([t, depth]) => todoToItem(t, depth))
      )
    }

    for (const [sid, goal] of Object.entries(goals)) {
      push(sid, [goalToItem(goal)])
    }

    for (const [sid, list] of Object.entries(subs)) {
      push(sid, list.filter(s => s.status === 'running' || s.status === 'queued').map(subToItem))
    }

    for (const [sid, list] of Object.entries(background)) {
      push(sid, list)
    }

    let unchanged = Object.keys(prevStatusItems).length === Object.keys(out).length

    for (const sid of Object.keys(out)) {
      out[sid] = stabilizeItems(prevStatusItems[sid], out[sid]!)
      unchanged &&= out[sid] === prevStatusItems[sid]
    }

    return (prevStatusItems = unchanged ? prevStatusItems : out)
  }
)

// Fixed render order for the groups in the stack (top → bottom, above queue).
const TYPE_ORDER: readonly StatusItemType[] = ['goal', 'todo', 'subagent', 'background']

export interface StatusGroup {
  items: ComposerStatusItem[]
  type: StatusItemType
}

export function groupStatusItems(items: readonly ComposerStatusItem[]): StatusGroup[] {
  const byType = new Map<StatusItemType, ComposerStatusItem[]>()

  for (const item of items) {
    const list = byType.get(item.type)

    if (list) {
      list.push(item)
    } else {
      byType.set(item.type, [item])
    }
  }

  return TYPE_ORDER.filter(type => byType.has(type)).map(type => ({ items: byType.get(type)!, type }))
}

const writeBackground = (sid: string, items: ComposerStatusItem[], snapshotAt: number | undefined) => {
  const current = $backgroundStatusBySession.get()
  const next = { ...current }

  if (items.length > 0) {
    next[sid] = items

    if (snapshotAt !== undefined) {
      backgroundWrittenAt.set(items, snapshotAt)
    }
  } else {
    delete next[sid]
  }

  $backgroundStatusBySession.set(next)
}

// Filtering a snapshot changes its rows, not when or where it was read.
function writeFilteredBackground(sid: string, items: ComposerStatusItem[], previous: readonly ComposerStatusItem[]) {
  const origin = ambientSnapshots.get(previous)
  if (origin) {
    ambientSnapshots.set(items, origin)
  }
  writeBackground(sid, items, backgroundWrittenAt.get(previous))
}

// `tui_gateway` process.list entry (terminal_backends/process_registry.list_sessions + output_tail).
interface GatewayProcessEntry {
  command?: string
  exit_code?: number
  output_tail?: string
  ports?: number[]
  session_id?: string
  status?: string
}

const toBackgroundItem = (proc: GatewayProcessEntry): ComposerStatusItem => {
  const exited = proc.status === 'exited'
  const exitCode = typeof proc.exit_code === 'number' ? proc.exit_code : undefined

  return {
    exitCode,
    id: proc.session_id ?? '',
    output: proc.output_tail || undefined,
    ports: !exited && proc.ports?.length ? proc.ports : undefined,
    state: exited ? (exitCode ? 'failed' : 'done') : 'running',
    title: (proc.command ?? '').split('\n')[0]!.trim() || 'background process',
    type: 'background'
  }
}

const sameItem = (a: ComposerStatusItem, b: ComposerStatusItem) =>
  a.state === b.state &&
  a.title === b.title &&
  a.output === b.output &&
  a.exitCode === b.exitCode &&
  String(a.ports ?? '') === String(b.ports ?? '')

function backgroundOwner(runtimeId: string) {
  return runtimeSessionOwner(runtimeId) ?? knownOwnerForSession(runtimeId)
}

function ownedCompressionTip(
  stored: string,
  owner: ReturnType<typeof knownOwnerForSession>,
  rows: ReturnType<typeof sessionsWithHydratedProjects>
) {
  return rows.find((row: (typeof rows)[number] & { connection_id?: string | null; profile?: string | null }) => {
    if (row.id !== stored || (!row._lineage_root_id && !row._lineage_ids?.length)) {
      return false
    }
    if (!row.connection_id) {
      // Legacy metadata describes the profile only. The two runtime owners
      // must still match in full before any row can be retired.
      const profile = typeof owner === 'string' ? owner : (owner?.targetProfile ?? owner?.profile)
      return sameSessionOwner(profile, row.profile)
    }
    const route = sessionOwnerRouteFromRow({ connection_id: row.connection_id, profile: row.profile ?? 'default' })
    return route && sessionOwnerMatchesRoute(owner, route)
  })
}

function notifyFinishedJobs(
  sid: string,
  prev: ComposerStatusItem[],
  fresh: Map<string, ComposerStatusItem>,
  retired: ReadonlySet<string>
) {
  // running → exited since the last snapshot = a background process just finished.
  const prevState = new Map(prev.map(item => [item.id, item.state]))

  for (const [id, item] of fresh) {
    if (item.state !== 'running' && (prevState.get(id) === 'running' || retired.has(id))) {
      let body = item.title

      if (item.exitCode !== undefined) {
        body += ` (exit ${item.exitCode})`
      }

      if (item.output) {
        const tailLines = item.output.trim().split('\n').slice(-3)

        if (tailLines.length > 0) {
          body += '\n' + tailLines.join('\n')
        }
      }

      dispatchNativeNotification({
        body,
        kind: 'backgroundDone',
        sessionId: sid,
        title: translateNow(
          item.state === 'failed'
            ? 'notifications.native.backgroundFailedTitle'
            : 'notifications.native.backgroundDoneTitle'
        )
      })
    }
  }
}

// A resumed pane can leave the previous runtime mounted. Its last running
// snapshot must not outlive a newer authoritative list for the same chat.
// Only the lineage tip covers its ancestors, never the other way round.
function retireSupersededRows(sid: string, running: ReadonlySet<string>, issued: number) {
  const retired = new Set<string>()
  const background = $backgroundStatusBySession.get()
  const pending = new Map([...pendingRefreshes.values()].map(read => [read.sid, read.socket]))
  const peers = new Set([...Object.keys(background), ...pending.keys()])
  peers.delete(sid)
  if (!peers.size) {
    return retired
  }

  const stored = storedIdForRuntime(sid)
  const rows = sessionsWithHydratedProjects($sessions.get(), $portalProjectSessions.get())
  const aliases = lineageAliases(stored, rows)

  if (hasAmbiguousRosterRoute(aliases, $liveWorkRosterRoutes.get())) {
    return retired
  }

  const owner = backgroundOwner(sid)
  const tip = aliases.length > 1 ? ownedCompressionTip(stored, owner, rows) : undefined

  for (const other of peers) {
    if ((refreshAppliedBySession.get(other) ?? 0) > issued) {
      continue
    }

    const key = storedIdForRuntime(other)
    if (key !== stored && key !== tip?._lineage_root_id && !tip?._lineage_ids?.includes(key)) {
      continue
    }

    const peer = backgroundOwner(other)
    const socket = pendingRefreshes.get(issued)?.socket
    const items = background[other]
    const peerSocket = items ? ambientSnapshots.get(items)?.deref() : pending.get(other)
    const sameSocket = !owner && !peer && socket && socket === peerSocket
    if (!sameSocket && !sameSessionOwner(owner, peer)) {
      continue
    }

    // Even a peer's first read may arrive late with a now-finished job.
    refreshAppliedBySession.set(other, issued)
    if (!items) {
      continue
    }

    const kept = items.filter(item => {
      if (item.state !== 'running' || running.has(item.id)) {
        return true
      }
      retired.add(item.id)
      return false
    })

    if (kept.length !== items.length) {
      writeFilteredBackground(other, kept, items)
      noteBackgroundSettled(other, kept, items)
    }
  }
  return retired
}

/**
 * Layout-stable sync of the registry snapshot into the store: existing rows
 * keep their position (status flips happen in place, never reorder), new
 * processes append, dismissed ids stay gone, and unchanged rows keep their
 * object identity so memoised rows skip re-rendering.
 */
export function reconcileBackgroundProcesses(sid: string, procs: GatewayProcessEntry[], issued = ++refreshSequence) {
  if (issued <= (refreshAppliedBySession.get(sid) ?? 0)) {
    return
  }
  refreshAppliedBySession.set(sid, issued)
  const retired = retireSupersededRows(
    sid,
    new Set(procs.filter(proc => proc.status !== 'exited').map(proc => proc.session_id ?? '')),
    issued
  )
  const dismissed = dismissedBySession.get(sid)

  const fresh = new Map(
    procs
      .filter(proc => proc.session_id && !dismissed?.has(proc.session_id))
      .map(proc => [proc.session_id!, toBackgroundItem(proc)])
  )

  const prev = $backgroundStatusBySession.get()[sid] ?? []

  notifyFinishedJobs(sid, prev, fresh, retired)

  const kept = prev.flatMap(old => {
    const next = fresh.get(old.id)
    fresh.delete(old.id)

    return next ? [sameItem(old, next) ? old : next] : []
  })

  const next = [...kept, ...fresh.values()]

  // A snapshot with no RUNNING row is authoritative proof the session has no
  // live background process. Record when it arrived so the durable stored-id
  // projection can release a held row from a previous runtime binding.
  noteBackgroundSettled(sid, next, prev)

  // Dismissals only need remembering while the registry still reports the id.
  if (dismissed) {
    const reported = new Set(procs.map(proc => proc.session_id))

    for (const id of dismissed) {
      if (!reported.has(id)) {
        dismissed.delete(id)
      }
    }
  }

  // Arm the self-clear on every finished task (failures linger longer); cancel
  // it for anything running again or gone from the snapshot.
  const finishedDelay = new Map(
    next
      .filter(item => item.state !== 'running')
      .map(item => [item.id, item.state === 'failed' ? FAILURE_LINGER_MS : SUCCESS_LINGER_MS])
  )

  for (const [id, delay] of finishedDelay) {
    scheduleAutoDismiss(sid, id, delay)
  }

  for (const id of [...(autoClearTimers.get(sid)?.keys() ?? [])]) {
    if (!finishedDelay.has(id)) {
      cancelAutoDismiss(sid, id)
    }
  }

  if (next.length === prev.length && next.every((item, i) => item === prev[i])) {
    return
  }

  const socket = pendingRefreshes.get(issued)?.socket
  if (socket) {
    ambientSnapshots.set(next, new WeakRef(socket))
  }
  writeBackground(sid, next, Date.now())
}

// Per-session `process.list` ordering: each call takes the next issued number,
// and a response applies only if it is newer than the last one applied (or the
// floor a rewind reset raised). A slow earlier read (e.g. from mount before a
// background spawn) never overwrites a newer snapshot, while overlapping reads
// that each outlive the 5s poll still land, and a newer read that fails doesn't
// discard an older success.
let refreshSequence = 0
// Ownerless reads only cover each other if dispatched through the same socket.
const pendingRefreshes = new Map<number, { sid: string; socket?: object }>()
const ambientSnapshots = new WeakMap<readonly ComposerStatusItem[], WeakRef<object>>()
const refreshAppliedBySession = new Map<string, number>()
const latestRefreshBySession = new Map<
  string,
  { clock: number; gateway: object; ok: boolean; pending: boolean; settled: Promise<boolean> }
>()

/** True (or a promise resolving true) when a `process.list` for `sid` on the
 *  current gateway started strictly after `sinceClock` and succeeded (or is
 *  still in flight). Callers that defer to an in-flight read wait on the
 *  returned promise and retry if it fails. */
export function backgroundRefreshSince(sid: string, sinceClock: number): boolean | Promise<boolean> {
  const gateway = $gateway.get()
  const entry = latestRefreshBySession.get(sid)

  if (!gateway || !entry || entry.gateway !== gateway || entry.clock <= sinceClock) {
    return false
  }

  return entry.pending ? entry.settled : entry.ok
}

// Coalesce `agent.terminal.output` discovery probes per (session, process) so a
// burst of output chunks from a newly spawned process triggers at most one
// `process.list` per cooldown window while still surfacing unlisted rows fast.
const OUTPUT_PROBE_COOLDOWN_MS = 5_000
const outputProbeAtByKey = new Map<string, number>()

export function resetBackgroundPollingGuard(sid?: string): void {
  resetRuntimeGoneGuard(sid)

  if (sid) {
    latestRefreshBySession.delete(sid)
    const prefix = `${sid}\0`

    for (const key of outputProbeAtByKey.keys()) {
      if (key.startsWith(prefix)) {
        outputProbeAtByKey.delete(key)
      }
    }

    return
  }

  latestRefreshBySession.clear()
  outputProbeAtByKey.clear()
}

/** Trigger a coalesced `process.list` when live `agent.terminal.output` arrives
 *  for a background process not yet listed in `$backgroundStatusBySession`. */
export function ensureBackgroundProcessListed(sid: string, processId: string): void {
  if (!sid || !processId || isSessionGone(sid)) {
    return
  }

  if (($backgroundStatusBySession.get()[sid] ?? []).some(item => item.id === processId)) {
    return
  }

  if (dismissedBySession.get(sid)?.has(processId)) {
    return
  }

  const key = `${sid}\0${processId}`
  const now = Date.now()
  const last = outputProbeAtByKey.get(key)

  if (last !== undefined && now - last < OUTPUT_PROBE_COOLDOWN_MS) {
    return
  }

  outputProbeAtByKey.set(key, now)
  void refreshBackgroundProcesses(sid)
}

/** Pull the session's live process snapshot from the gateway. */
export async function refreshBackgroundProcesses(sid: string): Promise<void> {
  const gateway = $gateway.get()

  if (!sid || !gateway || isSessionGone(sid)) {
    return
  }

  const seq = ++refreshSequence
  const clock = nextSessionClock()
  let resolveSettled!: (ok: boolean) => void
  const settled = new Promise<boolean>(resolve => {
    resolveSettled = resolve
  })
  const entry = { clock, gateway, ok: false, pending: true, settled }
  latestRefreshBySession.set(sid, entry)
  pendingRefreshes.set(seq, knownOwnerForSession(sid) ? { sid } : { sid, socket: gateway })
  const rebinds = sessionRebindCount(sid)

  try {
    const result = await requestForOwnedSession<{ processes?: GatewayProcessEntry[] }>(
      sid,
      ambientRequestFor(gateway),
      'process.list',
      { session_id: sid }
    )

    entry.ok = true
    entry.pending = false
    resolveSettled(true)

    if (seq <= (refreshAppliedBySession.get(sid) ?? 0)) {
      return
    }

    reconcileBackgroundProcesses(sid, result?.processes ?? [], seq)
    // The binding answered, so it is healthy: refund the stored session's
    // recovery budget (a heal that stuck must not count against the next one).
    noteRuntimeAlive(sid)
  } catch (error) {
    entry.ok = false
    entry.pending = false
    resolveSettled(false)

    // A gone session never comes back under this runtime id: stop polling it,
    // or the 5s timer hammers the gateway with 4001s for the window's lifetime.
    // Unless the verdict is stale: a newer read already landed (or a rewind
    // raised the floor), or the session rebound since this read went out. An
    // accepted verdict raises the floor so an older success can't paint rows
    // that nothing will poll again.
    if (isSessionGoneForBackgroundPolling(error)) {
      if (seq > (refreshAppliedBySession.get(sid) ?? 0) && sessionRebindCount(sid) === rebinds) {
        refreshAppliedBySession.set(sid, seq)
        markSessionGone(sid)
      }

      return
    }

    // Transient socket loss — the next trigger (event or poll) retries.
  } finally {
    pendingRefreshes.delete(seq)
  }
}

/** X on a finished row: drop it now and keep it dropped across refreshes. */
export function dismissBackgroundProcess(sid: string, id: string) {
  cancelAutoDismiss(sid, id)

  const dismissed = dismissedBySession.get(sid) ?? new Set<string>()
  dismissed.add(id)
  dismissedBySession.set(sid, dismissed)

  const list = $backgroundStatusBySession.get()[sid] ?? []

  const remaining = list.filter(item => item.id !== id)

  writeFilteredBackground(sid, remaining, list)
  noteBackgroundSettled(sid, remaining, list)
}

/** X on a running row: kill the process for real, THEN drop the row. Only drop
 *  on a confirmed kill — dismissing unconditionally (the old behavior) hid the
 *  row while the process lived on, stranding rogue tasks. On failure the row
 *  stays so the user can retry / see it didn't die. */
export async function stopBackgroundProcess(sid: string, id: string): Promise<void> {
  const gateway = $gateway.get()

  if (isSessionGone(sid)) {
    // The backend has already declared this runtime gone, so there is no
    // authoritative process left to kill through this session. Remove the
    // stale local row instead of leaving the Stop button permanently inert.
    dismissBackgroundProcess(sid, id)

    return
  }

  if (!gateway) {
    notifyError(new Error('Gateway is not connected'), 'Could not stop the process')

    return
  }

  try {
    await requestForOwnedSession(sid, ambientRequestFor(gateway), 'process.kill', { process_id: id, session_id: sid })
    dismissBackgroundProcess(sid, id)
  } catch (err) {
    if (isSessionGoneForBackgroundPolling(err)) {
      dismissBackgroundProcess(sid, id)
      markSessionGone(sid)

      return
    }

    notifyError(err, 'Could not stop the process')
  }
}

/**
 * Rewind cleanup: a restore/edit discards the turns that spawned these
 * processes, so they belong to an abandoned timeline. Kill the live ones and
 * drop every row. Ids are marked dismissed so an in-flight `process.list` poll
 * (kill is async) can't resurrect them; reconcile garbage-collects those once
 * the registry stops reporting them.
 */
export function resetSessionBackground(sid: string) {
  if (!sid) {
    return
  }

  // Every read already in flight belongs to the abandoned timeline.
  refreshAppliedBySession.set(sid, refreshSequence)
  const prefix = `${sid}\0`

  for (const key of outputProbeAtByKey.keys()) {
    if (key.startsWith(prefix)) {
      outputProbeAtByKey.delete(key)
    }
  }

  cancelAllAutoDismiss(sid)

  const gateway = $gateway.get()
  const list = $backgroundStatusBySession.get()[sid] ?? []
  const dismissed = dismissedBySession.get(sid) ?? new Set<string>()

  for (const item of list) {
    dismissed.add(item.id)

    if (item.state === 'running') {
      if (gateway && !isSessionGone(sid)) {
        void requestForOwnedSession(sid, ambientRequestFor(gateway), 'process.kill', {
          process_id: item.id,
          session_id: sid
        }).catch(error => {
          if (isSessionGoneForBackgroundPolling(error)) {
            markSessionGone(sid)
          }
        })
      }
    }
  }

  dismissedBySession.set(sid, dismissed)
  writeBackground(sid, [], undefined)
  noteBackgroundSettled(sid, [], list)
}
