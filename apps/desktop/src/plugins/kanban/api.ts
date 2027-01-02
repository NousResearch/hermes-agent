/**
 * Kanban data layer. Everything goes through `ctx.rest` — the plugin's own
 * `/api/plugins/kanban/*` FastAPI router (`plugins/kanban/dashboard/plugin_api.py`),
 * reused as-is via the desktop's namespace-scoped REST door. No new backend.
 *
 * Fetching, caching, polling, dedupe, and invalidation are React Query's job
 * (the app's standard, via the SDK). This module owns the query keys, the REST
 * calls, and the selected-board atom — every call passes `?board=<slug>` so the
 * desktop's selection never flips the server-wide current-board pointer.
 *
 * Every query key and the persisted board selection are scoped by the ACTIVE
 * CONNECTION `ctx.rest` reaches (`restMachine`): a board lives on ONE gateway, so a
 * connection switch must be a clean cache miss (the hermes-bots roster
 * pattern), and each gateway remembers its own selected board instead of
 * pinning a slug the next gateway 404s on.
 */

import {
  atom,
  captureGatewayFileDownload,
  host,
  type PluginOs,
  type PluginRestOptions,
  type PluginStorage,
  type PluginTranslate,
  queryClient,
  useValue
} from '@hermes/plugin-sdk'

// Native completion notification.
import { bindCompletionNotify, type CompletionEvent, onKanbanEventsFrame } from './completion-notify'
import type {
  BoardExportResult,
  BoardImportResult,
  BoardMeta,
  BoardsResponse,
  KanbanAgentProject,
  KanbanBoard,
  KanbanProfile,
  KanbanStats,
  KanbanTask,
  KanbanTaskDetail,
  OrchestrationSettings,
  TaskEstimate,
  WorkerLog,
  WorkerMinute
} from './types'

type Rest = <T>(path: string, opts?: PluginRestOptions) => Promise<T>
type Socket = (path: string, onMessage: (data: unknown) => void) => () => void

let rest: null | Rest = null
let os: null | PluginOs = null

/** Selected board slug ('' = the server's current board). Persisted. */
export const $boardSlug = atom<string>('')

/** Pinned board slugs, in tab order, for the active connection. Persisted. */
export const $pinnedBoards = atom<string[]>([])

export function setBoardPinned(slug: string, pinned: boolean): void {
  const current = $pinnedBoards.get()

  if (current.includes(slug) !== pinned) {
    $pinnedBoards.set(pinned ? [...current, slug] : current.filter(item => item !== slug))
  }
}

/** Move `slug` into `target`'s position. */
export function movePinnedBoard(slug: string, target: string): void {
  const next = [...$pinnedBoards.get()]
  const from = next.indexOf(slug)
  const to = next.indexOf(target)

  if (from < 0 || to < 0 || from === to) {
    return
  }

  next.splice(from, 1)
  next.splice(to, 0, slug)
  $pinnedBoards.set(next)
}

/** Whether the "how this board works" intro was dismissed. Persisted. */
export const $introDismissed = atom<boolean>(false)

/** Sub-group the Running lane by assignee (the dashboard's "lanes by
 *  profile"). Persisted. */
export const $lanesByProfile = atom<boolean>(false)

/** Per-lane collapse OVERRIDES (true=collapsed, false=expanded). Absence means
 *  auto: empty lanes collapse to a rail, occupied lanes expand. Persisted. */
export const $collapsedLanes = atom<Record<string, boolean>>({})

/** Cache scope of the local pool — the SDK atom's own spelling. */
const LOCAL_SCOPE = 'local'

const KANBAN_KEY_ROOT = ['kanban'] as const

const BOARD_SLUG_KEY = 'boardSlug'
const PINNED_BOARDS_KEY = 'pinnedBoards'
const INTRO_KEY = 'introDismissed'
const LANES_KEY = 'lanesByProfile'
const COLLAPSED_KEY = 'collapsedLanes'

// Last frame cursor per (connection, board) this plugin bind. The socket
// reopens on every board switch and connection change; resuming from the last
// frame replays only what was missed. Keyed by connection so one gateway's
// cursor cannot resume another's stream. Cleared on bind/unbind — events that
// land while the plugin is unloaded are not replayed.
const eventCursorByBoard = new Map<string, number>()

function cursorKey(scope: string, slug: string): string {
  return `${scope}\0${slug}`
}

function snapshotCursor(scope: string, slug: string): number | undefined {
  for (const archived of [false, true]) {
    const board = queryClient.getQueryData<KanbanBoard>(boardKey(scope, slug, archived))

    if (typeof board?.latest_event_id === 'number') {
      return board.latest_event_id
    }
  }

  return undefined
}

/** Cursor a fresh socket starts from: the last frame this connection saw, else
 *  the cached board snapshot's tail. Undefined means nothing is known yet —
 *  fetch the snapshot before opening, never open at since=0. */
function eventsSince(scope: string, slug: string): number | undefined {
  const seen = eventCursorByBoard.get(cursorKey(scope, slug))

  if (typeof seen === 'number') {
    return seen
  }

  return snapshotCursor(scope, slug)
}

function eventsUrl(slug: string, since: number | undefined): string {
  const params = new URLSearchParams()

  if (slug) {
    params.set('board', slug)
  }

  if (since !== undefined) {
    params.set('since', String(since))
  }

  const query = params.toString()

  return query ? `/events?${query}` : '/events'
}

function boardSnapshotPath(slug: string): string {
  return slug ? `/board?board=${encodeURIComponent(slug)}` : '/board'
}

/** Cache-scope id for the connection `ctx.rest` reaches — the segment every query key
 *  embeds. `'local'` covers the pre-descriptor null; the SDK atom already
 *  reports 'local' for the local pool. For NON-rendering code (mutations,
 *  socket frames); rendering components use `useKanbanScope` so the keys they
 *  build during render recompute when the connection changes. */
export function kanbanConnectionScope(): string {
  return restMachine(host.state.connectionId.get())
}

export function useKanbanScope(): string {
  return restMachine(useValue(host.state.connectionId), useValue(host.state.focusedSessionOwner))
}

/** The machine `ctx.rest` reaches: that of the chat in front, else the window's. A chat on another machine
 *  shows that machine's boards, so they are filed under it and never under the window's. */
function restMachine(window: null | string, owner = host.state.focusedSessionOwner.get()): string {
  return owner?.connectionId || window || LOCAL_SCOPE
}

/** Where a request issued NOW is routed, as a cache scope. The request tag
 *  moves before the connection descriptor publishes, and React re-keys the
 *  observers later still — so between the two an observer can sit on the
 *  outgoing scope's key while a fetch would land on the incoming backend. */
const routedScope = (): string => restMachine(host.activeConnectionId())

/** `enabled` for every kanban query: only fetch while the key's scope is the
 *  routed one. A switch's app-wide invalidation then leaves the outgoing
 *  observers alone (the incoming keys are already a cache miss) instead of
 *  writing the new gateway's payload under the old connection's key — which
 *  would paint on the way back. Installed as the `['kanban']` query default in
 *  `bindApi`; sites with their own `enabled` compose it. */
export const routedToScope = (query: { queryKey: readonly unknown[] }): boolean => query.queryKey[2] === routedScope()

/** A board view, the status-bar counts of a board (they share the board key prefix), or the switcher's boards. */
type View = ReturnType<ReturnType<typeof queryClient.getQueryCache>['findAll']>[number]

/** Views whose next read has not started yet; that read will show every change made until it does. */
const owed = new WeakSet<View>()

/** Key of the mutations that paint their own optimistic version of one view (its `boardKey`) and re-read it
 *  when they settle. It names the view, so an edit still being saved says nothing about any other. */
export const boardEditKey = (view: readonly unknown[]) => ['kanban', 'board-edit', ...view.slice(2)] as const

export const pendingEdits = (view: readonly unknown[]) =>
  queryClient.isMutating({ exact: true, mutationKey: boardEditKey(view) })

/**
 * Re-read a connection's boards after a change made here. A view with an optimistic edit still being saved is
 * left out: the gateway does not have that edit yet, so its card would jump back; the edit re-reads the view
 * when it settles. `settling` is the view of the edit that calls this, which itself still counts as pending.
 */
export async function rereadBoards(scope: string, settling?: readonly unknown[]): Promise<void> {
  const own = settling && JSON.stringify(settling)

  const views = queryClient.getQueryCache().findAll({
    predicate: ({ queryKey }) => pendingEdits(queryKey) <= (JSON.stringify(queryKey) === own ? 1 : 0),
    queryKey: boardKeyPrefix(scope)
  })

  const reads = views.map(({ queryKey }) => ({
    done: queryClient.invalidateQueries({ exact: true, queryKey }),
    isBoard: queryKey.at(-1) !== 'stats'
  }))

  // The gateway joins identical reads, so these may be answered by one from before the change.
  views.forEach(view => void readAgain(view))

  // Nothing may wait for the counts.
  await Promise.all(reads.filter(read => read.isBoard).map(read => read.done))
}

/** Put back the board from before a refused edit, unless a later edit of the view is still being saved: that
 *  one is not in the old board, and re-reads the view when it settles. */
export function undoEdit(view: readonly unknown[], previous: KanbanBoard | undefined): void {
  if (previous && pendingEdits(view) <= 1) {
    queryClient.setQueryData(view, previous)
  }
}

/**
 * Read `view` once more after the read it is busy with, which may predate the change just reported. That one is
 * never restarted: agents write faster than a large board is read, so no read would ever finish. The next one
 * is owed to the view, whatever happens to the socket, board or gateway that reported the change. It starts as
 * the other ends, on no timer: a page busy drawing a large board can hold a timer back for 20 seconds.
 */
async function readAgain(view: View): Promise<void> {
  if (owed.has(view)) {
    return
  }

  owed.add(view)

  // Until it is idle; a query thrown away while reading keeps its status, but starts no other read.
  for (let read: View['promise']; view.state.fetchStatus === 'fetching' && view.promise !== read; ) {
    read = view.promise
    await Promise.allSettled([read])
  }

  owed.delete(view)

  // An optimistic edit re-reads its view itself once the gateway has it; reading now would paint the board
  // from before the edit. A view that is not on screen is only marked, and read when it is next shown.
  if (pendingEdits(view.queryKey) === 0) {
    void queryClient.invalidateQueries({ exact: true, queryKey: view.queryKey })
  }
}

/** Re-read what is on screen under `queryKey`. A view already owed a read shows this change with it, and one with
 *  an edit still being saved is re-read by the edit. */
function changed(queryKey: readonly unknown[]): void {
  const views = { predicate: (view: View) => !owed.has(view) && pendingEdits(view.queryKey) === 0, queryKey }
  const running = queryClient.getQueryCache().findAll({ ...views, fetchStatus: 'fetching' })

  void queryClient.invalidateQueries(views, { cancelRefetch: false })
  running.forEach(view => void readAgain(view))
}

/** One live `task_events` frame → precise cache invalidation: the board, plus
 *  each touched task's detail. The polls (60s board, 3-30s open drawer) stay as
 *  the fallback — the socket just makes the board feel instant. */
function onEventsFrame(scope: string, slug: string, data: unknown, selectedSlug = slug): void {
  const frame = data as { cursor?: unknown; events?: CompletionEvent[] }

  if (typeof frame?.cursor === 'number') {
    eventCursorByBoard.set(cursorKey(scope, slug), frame.cursor)
  }

  // Heartbeats only renew worker liveness. The existing polls refresh that
  // metadata; refetching every board and drawer per worker defeats their cadence.
  // Advance the socket cursor above even when there is nothing to invalidate.
  const events = frame?.events?.filter(event => event.kind !== 'heartbeat')

  if (events?.length) {
    changed(boardKeyPrefix(scope))
    // Any event can change a board's card count — keep the switcher badge honest.
    changed(boardsKey(scope))

    for (const taskId of new Set(events.map(event => event.task_id).filter(Boolean))) {
      void queryClient.invalidateQueries({ queryKey: taskKey(scope, slug, taskId!) })

      if (selectedSlug !== slug) {
        void queryClient.invalidateQueries({ queryKey: taskKey(scope, selectedSlug, taskId!) })
      }
    }
  }

  // Completion notification (after invalidation so notify failure never
  // interferes with cache invalidation). It gets the heartbeats too: the first
  // frame seeds its baseline, and a baseline fetched only when the first
  // terminal event lands already includes that event, so it would never notify.
  void onKanbanEventsFrame(slug, frame?.events).catch(() => undefined)
}

// A persisted, subscribable atom (the structural slice we need — avoids
// importing nanostore's type just to describe one).
interface Persisted<T> {
  get(): T
  set(value: T): void
  listen(cb: (value: T) => void): () => void
}

/** Bind the plugin's doors at register time and return a disposer the host
 *  runs on unload/disable — so nothing (store sync, socket) survives a toggle
 *  or duplicates on re-enable. The events socket is pinned to a board at
 *  handshake, so a board switch closes + reopens it. */
export function bindApi(
  r: Rest,
  storage: PluginStorage,
  socket: Socket,
  notifyDoors?: { os?: PluginOs; t?: PluginTranslate }
): () => void {
  rest = r
  os = notifyDoors?.os ?? null
  bindCompletionNotify(r, notifyDoors?.t, notifyDoors?.os)
  const unsubs: Array<() => void> = []

  queryClient.setQueryDefaults(KANBAN_KEY_ROOT, { enabled: routedToScope })
  unsubs.push(() => queryClient.setQueryDefaults(KANBAN_KEY_ROOT, {}))

  // Hydrate an atom from storage and keep storage in sync with it.
  const persist = <T>(atom: Persisted<T>, key: string, fallback: T) => {
    atom.set(storage.get(key, fallback))
    unsubs.push(atom.listen(value => storage.set(key, value)))
  }

  persist($introDismissed, INTRO_KEY, false)
  persist($lanesByProfile, LANES_KEY, false)
  persist($collapsedLanes, COLLAPSED_KEY, {})

  eventCursorByBoard.clear()
  // Nothing was followed while the plugin was off: what it had read is read again when shown.
  void queryClient.invalidateQueries({ queryKey: KANBAN_KEY_ROOT, refetchType: 'none' })

  let close: (() => void) | null = null
  let socketGeneration = 0

  const dial = (scope: string, slug: string, since: number | undefined) => {
    const generation = socketGeneration
    const selectedSlug = $boardSlug.get()

    return socket(eventsUrl(slug, since), data => {
      if (generation === socketGeneration) {
        onEventsFrame(scope, slug, data, selectedSlug)
      }
    })
  }

  const open = (selectedSlug: string) => {
    const generation = ++socketGeneration
    const scope = kanbanConnectionScope()

    close?.()
    close = null

    const openResolved = (slug: string) => {
      if (generation !== socketGeneration) {
        return
      }

      const since = eventsSince(scope, slug)

      if (since !== undefined) {
        close = dial(scope, slug, since)

        return
      }

      // No cached tail yet. Wait for the snapshot and open at its
      // latest_event_id. A board switch or unload bumps the generation so a
      // late snapshot cannot open a stale socket. A failed fetch still opens
      // with no since — the server starts at the tail rather than replaying.
      void queryClient
        .fetchQuery({
          queryFn: () => r<KanbanBoard>(boardSnapshotPath(slug)),
          queryKey: boardKey(scope, slug, false)
        })
        .then(board => {
          if (generation !== socketGeneration) {
            return
          }

          const tail = typeof board?.latest_event_id === 'number' ? board.latest_event_id : undefined

          close = dial(scope, slug, tail)
        })
        .catch(() => {
          if (generation !== socketGeneration) {
            return
          }

          close = dial(scope, slug, undefined)
        })
    }

    if (selectedSlug) {
      openResolved(selectedSlug)

      return
    }

    // Resolve the alias BEFORE the handshake: /events is pinned to its board
    // when opened. Resolving on each frame could classify an old socket's
    // events against a different server-current board's cursor.
    void r<BoardsResponse>('/boards')
      .then(boards => openResolved(typeof boards.current === 'string' ? boards.current : ''))
      .catch(() => openResolved('')) // Keep live cache invalidation; notifications fail closed.
  }

  // The local connection keeps the BARE key (the bare-local rule of
  // lib/connection-scoped: byte-identical storage for single-backend users, and
  // the slug picked before per-connection keys existed survives the upgrade).
  // Remotes are suffixed by registry id. Pins follow the same rule: boards
  // belong to a gateway, so each connection keeps its own tabs.
  const scopedKey = (key: string) => {
    const scope = kanbanConnectionScope()

    return scope === LOCAL_SCOPE ? key : `${key}.${scope}`
  }

  const slugStorageKey = () => scopedKey(BOARD_SLUG_KEY)

  const restorePins = () => {
    const stored = storage.get<unknown>(scopedKey(PINNED_BOARDS_KEY), [])
    const slugs = Array.isArray(stored) ? stored.filter((s): s is string => typeof s === 'string' && !!s) : []

    $pinnedBoards.set([...new Set(slugs)])
  }

  restorePins()
  unsubs.push($pinnedBoards.listen(pins => storage.set(scopedKey(PINNED_BOARDS_KEY), pins)))
  $boardSlug.set(storage.get(slugStorageKey(), ''))
  unsubs.push($boardSlug.listen(slug => storage.set(slugStorageKey(), slug)))
  open($boardSlug.get())
  unsubs.push($boardSlug.listen(open))
  let shownScope = kanbanConnectionScope()

  const rescope = () => {
    const next = kanbanConnectionScope()

    // Query keys embed the scope, so the new connection is already a cache
    // miss; only the LIVE bindings (socket, slug) follow it. The boot-time
    // null → 'local' publish is the same scope, not a switch. A changed slug
    // reopens the socket through the $boardSlug listener above; an unchanged
    // slug still needs a dial because the backend behind it changed.
    if (next === shownScope) {
      return
    }

    shownScope = next
    restorePins()
    const previous = $boardSlug.get()
    $boardSlug.set(storage.get(slugStorageKey(), ''))

    if ($boardSlug.get() === previous) {
      open(previous)
    }
  }

  unsubs.push(host.state.connectionId.listen(rescope), host.state.focusedSessionOwner.listen(rescope))

  return () => {
    socketGeneration += 1
    eventCursorByBoard.clear()
    unsubs.forEach(unsub => unsub())
    close?.()
    rest = null
    os = null
  }
}

/** The plugin's OS door, for components too deep to be handed `ctx`. Null
 *  before `bindApi` and after unload. */
export const pluginOs = (): null | PluginOs => os

function call<T>(path: string, opts?: PluginRestOptions): Promise<T> {
  return rest ? rest<T>(path, opts) : Promise.reject(new Error('kanban api not ready'))
}

/** Append the selected board (and other params) to a path. */
function withBoard(path: string, params: Record<string, string> = {}, slug = $boardSlug.get()): string {
  const search = new URLSearchParams(params)

  if (slug) {
    search.set('board', slug)
  }

  const qs = search.toString()

  return qs ? `${path}?${qs}` : path
}

// ── query keys (connection- and board-scoped; scope is always segment [2]) ────

/** Prefix matching every board query on one connection (all slugs, both
 *  archived views) — the mutation-settled invalidation target. */
export const boardKeyPrefix = (scope: string) => ['kanban', 'board', scope] as const
export const boardKey = (scope: string, slug: string, archived: boolean) =>
  [...boardKeyPrefix(scope), slug, archived] as const
export const taskKey = (scope: string, slug: string, id: string) => ['kanban', 'task', scope, slug, id] as const
export const logKey = (scope: string, slug: string, id: string) => ['kanban', 'log', scope, slug, id] as const
export type ProgressView = 'board' | 'finished' | 'running'
export const minutesKey = (scope: string, slug: string, runs: number[], view: ProgressView) =>
  ['kanban', 'minutes', scope, slug, runs, view] as const
export const boardsKey = (scope: string) => ['kanban', 'boards', scope] as const
export const profilesKey = (scope: string) => ['kanban', 'profiles', scope] as const
export const projectsKey = (scope: string) => ['kanban', 'projects', scope] as const
export const orchestrationKey = (scope: string) => ['kanban', 'orchestration', scope] as const

// ── reads ─────────────────────────────────────────────────────────────────────

/** The board: only what its cards draw, or with `whole` every field. A gateway from before `cards=` ignores
 *  it and answers in full. `slug` is the view's own: a failed read is tried again, by when another board may
 *  be selected. */
export const fetchBoard = (archived: boolean, slug = $boardSlug.get(), whole = false) =>
  call<KanbanBoard>(
    withBoard(
      '/board',
      { ...(whole ? {} : { cards: 'compact' }), ...(archived ? { include_archived: 'true' } : {}) },
      slug
    )
  )

/** Per-status counts for the status bar. Takes the board from its key: a refetch
 *  racing a board switch must not write the new board's counts under the old one. */
export const statsKey = (scope: string, slug: string) => [...boardKeyPrefix(scope), slug, 'stats'] as const
export const fetchStats = (slug: string) =>
  call<KanbanStats>(slug ? `/stats?${new URLSearchParams({ board: slug })}` : '/stats')

export const fetchTask = async (id: string) => {
  const downloadAttachment = captureGatewayFileDownload()
  const detail = await call<KanbanTaskDetail>(withBoard(`/tasks/${id}`))

  return { ...detail, downloadAttachment }
}

/** Worker stdout/stderr tail (last 16 KiB — plenty for the drawer). */
export const fetchLog = (id: string) => call<WorkerLog>(withBoard(`/tasks/${id}/log`, { tail: '16384' }))

/** One request per visible batch, including when Running is grouped by profile. */
export async function fetchWorkerMinutes(runs: number[], view: ProgressView = 'board') {
  const result: Record<number, WorkerMinute[]> = {}
  const scope = routedScope()
  const slug = $boardSlug.get()

  for (let start = 0; start < runs.length; start += 64) {
    // Both the REST route and the selected board can change across the await.
    if (routedScope() !== scope || $boardSlug.get() !== slug) {
      break
    }

    const params: Record<string, string> = { runs: runs.slice(start, start + 64).join(',') }
    if (view !== 'board') {
      params.detail = 'true'
    }
    Object.assign(result, await call<Record<number, WorkerMinute[]>>(withBoard('/worker-minutes', params)))
  }

  return result
}

export const fetchBoards = () => call<BoardsResponse>('/boards')

export const fetchProfiles = () => call<{ profiles: KanbanProfile[] }>('/profiles')

/** First-class Hermes projects, for scoping a board's default workspace. */
/** Every agent's projects, each tagged with its owning agent (boards are shared by all agents). */
export async function fetchAgentProjects(): Promise<{ projects: KanbanAgentProject[] }> {
  const { projects } = await call<{ projects: Array<Omit<KanbanAgentProject, 'profile'> & { profile?: string }> }>(
    '/projects?all_agents=1'
  )

  // An older gateway ignores `all_agents` and lists the requesting agent's projects untagged:
  // '' = that agent (no owner is recorded, as before).
  return { projects: projects.map(project => ({ ...project, profile: project.profile ?? '' })) }
}

export const fetchOrchestration = () => call<OrchestrationSettings>('/orchestration')

// ── writes ────────────────────────────────────────────────────────────────────

// Every board edit nudges the dispatcher (debounced, fire-and-forget) so the
// change takes effect NOW instead of on the next 60s tick — create a ready
// task and the worker spawns immediately, no manual "nudge" ritual. The tick
// is lock-guarded and ~1ms when there's nothing to do, so over-nudging is
// free; failures are non-events (the periodic tick still exists).
let nudgeTimer: null | ReturnType<typeof setTimeout> = null

function autoNudge(): void {
  if (nudgeTimer != null) {
    clearTimeout(nudgeTimer)
  }

  nudgeTimer = setTimeout(() => {
    nudgeTimer = null
    nudgeDispatcher().catch(() => undefined)
  }, 400)
}

/** Resolve the write, then kick the dispatcher. Rejections pass through. */
function nudged<T>(write: Promise<T>): Promise<T> {
  return write.then(value => {
    autoNudge()

    return value
  })
}

export const patchTask = (id: string, patch: Record<string, unknown>) =>
  nudged(call(withBoard(`/tasks/${id}`), { method: 'PATCH', body: patch }))

export const createTask = (body: Record<string, unknown>) =>
  nudged(call<{ task: KanbanTask | null; warning?: string }>(withBoard('/tasks'), { method: 'POST', body }))

// Deleting can unblock dependants (a gone parent no longer gates), so it
// nudges too.
export const deleteTask = (id: string) => nudged(call(withBoard(`/tasks/${id}`), { method: 'DELETE' }))

/** One patch, many ids — independent per-id application; returns per-id
 *  outcomes so the UI can toast partial failures. */
export const bulkTasks = (ids: string[], patch: Record<string, unknown>) =>
  nudged(
    call<{ results: Array<{ id: string; ok: boolean; error?: string }> }>(withBoard('/tasks/bulk'), {
      method: 'POST',
      body: { ids, ...patch }
    })
  )

// No `author`: the server names the person (verified login, else the gateway host's account).
export const addComment = (id: string, body: string) =>
  call(withBoard(`/tasks/${id}/comments`), { method: 'POST', body: { body } })

export const reassignTask = (id: string, profile: string) =>
  nudged(call(withBoard(`/tasks/${id}/reassign`), { method: 'POST', body: { profile, reclaim_first: true } }))

export const reclaimTask = (id: string) => nudged(call(withBoard(`/tasks/${id}/reclaim`), { method: 'POST', body: {} }))

export const uploadAttachment = (id: string, upload: { filename: string; contentType?: string; bytes: ArrayBuffer }) =>
  call(withBoard(`/tasks/${id}/attachments`), { method: 'POST', upload })

/** A board's project and the agent whose store holds it ('' / '' = no project). */
export interface BoardProjectChoice {
  id: string
  profile: string
}

/** A board write's project fields: the owner only when known ('' = the requesting agent's). */
export const projectFields = (project: BoardProjectChoice) => ({
  project_id: project.id,
  ...(project.id && project.profile ? { project_profile: project.profile } : {})
})

export const createBoard = (slug: string, name: string, project?: BoardProjectChoice) =>
  call<{ board: { slug: string } }>('/boards', {
    method: 'POST',
    body: { slug, name, ...(project?.id ? projectFields(project) : {}) }
  })

/** Rough auxiliary-model estimate for a task (tokens + complexity). Makes a
 *  model call — gate behind an explicit user action + disclaimer. */
export const estimateTask = (id: string) =>
  call<TaskEstimate>(withBoard(`/tasks/${id}/estimate`), { method: 'POST', body: {} })

/** Estimate from typed title/body before a task exists (create dialog). */
export const estimateNew = (title: string, body: string) =>
  call<TaskEstimate>('/estimate', { method: 'POST', body: { title, body: body || undefined } })

/** Edit a board's display metadata + default project directory. Pass
 *  `default_workdir: ''` to clear it. Slug is immutable. */
export const updateBoard = (slug: string, patch: Record<string, unknown>) =>
  call<{ board: BoardMeta }>(`/boards/${encodeURIComponent(slug)}`, { method: 'PATCH', body: patch })

/** Archive a board to `boards/_archived/` — recoverable, and the backend
 *  refuses to touch `default`. (`?delete=true` hard-deletes; no caller yet.) */
export const deleteBoard = (slug: string) =>
  call<{ result: { action: string; new_path: string }; current: string }>(`/boards/${encodeURIComponent(slug)}`, {
    method: 'DELETE'
  })

// Board transfer exchanges filesystem paths, not bytes — the picker runs on
// the machine hosting the backend, so the backend reads and writes the file.

export const exportBoard = (slug: string, output: string) =>
  call<BoardExportResult>(`/boards/${encodeURIComponent(slug)}/export`, { method: 'POST', body: { output } })

export const importBoard = (archive: string) =>
  call<BoardImportResult>('/boards/import', { method: 'POST', body: { archive } })

export const nudgeDispatcher = () => call<{ spawned?: unknown[] }>(withBoard('/dispatch'), { method: 'POST', body: {} })

export const saveOrchestration = (patch: Record<string, unknown>) =>
  call<OrchestrationSettings>('/orchestration', { method: 'PUT', body: patch })

export const saveProfileDescription = (name: string, description: string) =>
  call(`/profiles/${encodeURIComponent(name)}`, { method: 'PATCH', body: { description } })

export const autoDescribeProfile = (name: string) =>
  call<{ ok: boolean; reason?: null | string; description?: null | string }>(
    `/profiles/${encodeURIComponent(name)}/describe-auto`,
    { method: 'POST', body: { overwrite: true } }
  )
