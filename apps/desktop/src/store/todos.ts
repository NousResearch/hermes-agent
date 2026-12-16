import { atom, computed } from 'nanostores'

import { keyedTimeouts } from '@/lib/keyed-timeouts'
import { stableRecord } from '@/lib/stable-array'
import { readJson, writeJson } from '@/lib/storage'
import { parseTodoRevision, parseTodos, type TodoItem } from '@/lib/todos'

import { $sessions, lineageAliases } from './session'
import { $storedIdByRuntime } from './stored-id-by-runtime'

/**
 * Live todo list per runtime session, rendered by the composer status stack
 * (the inline transcript panel is gone). Fed from two places:
 *
 * - live `todo` tool events (use-message-stream)
 * - stored-session hydration (desktop-controller) — but only when the list is
 *   still in flight, so reopening an old chat doesn't pin its finished plan
 *   above the composer forever.
 */
export const $todosBySession = atom<Record<string, TodoItem[]>>({})
export const $todoRevisionsBySession = atom<Record<string, number>>({})
/** Last authoritative snapshot, separate from the transient live panel. */
export const $retainedTodosBySession = atom<Record<string, TodoItem[]>>({})

export const todoListActive = (todos: readonly TodoItem[]) =>
  todos.some(t => t.status === 'pending' || t.status === 'in_progress')

let todoProgress: Readonly<Record<string, string>> = {}

/** Live "X/Y" per STORED session id, for the sidebar's inbox cards. The live
 *  map keys on runtime ids; this projects through the same storedSessionId +
 *  lineage-alias fallback as the working/attention projections, so the card
 *  finds its count under the id the sidebar knows. Cancelled items don't
 *  count toward either side of the fraction. Values are the rendered "X/Y"
 *  string — primitives, so stableRecord can suppress no-op emits. */
export const $todoProgressBySession = computed(
  [$todosBySession, $storedIdByRuntime, $sessions],
  (todosMap, bindings, sessions) => {
    const next: Record<string, string> = {}

    for (const [runtimeId, todos] of Object.entries(todosMap)) {
      const counted = todos.filter(t => t.status !== 'cancelled')

      if (counted.length === 0) {
        continue
      }

      const progress = `${counted.filter(t => t.status === 'completed').length}/${counted.length}`

      for (const alias of lineageAliases(bindings[runtimeId] ?? runtimeId, sessions)) {
        next[alias] = progress
      }
    }

    return (todoProgress = stableRecord(todoProgress, next))
  }
)

// Decide which todo list to restore when rehydrating a session from stored
// history. Rehydration runs *after* a turn completes, so an active list (last
// item still pending/in_progress) is stale — the turn ended without a final
// `todo` update — and must NOT be re-pinned (that would undo the turn-end
// clear and, because it's read back from history, resurrect on restart). Only
// a finished list is restored, so its short linger shows the last checkmark.
// Returns null when there's nothing to restore (caller should clear).
export function todosForHydration(todos: readonly TodoItem[] | null): TodoItem[] | null {
  return todos && !todoListActive(todos) ? [...todos] : null
}

// Once a list finishes (every item completed/cancelled), the final state
// lingers just long enough to see the last checkmark land, then the group
// drops out of the stack on its own.
const FINISHED_LINGER_MS = 4_000

// A retained checklist is a reviewable snapshot, but dismissed snapshots should
// stay dismissed when session history rehydrates them. Store only the durable
// session/lineage ids and revision (never task text); a newer revision re-arms it.
const RETAINED_TODO_DISMISSALS_KEY = 'hermes.desktop.retainedTodoDismissals.v1'
const MAX_RETAINED_TODO_DISMISSALS = 256
const MAX_RETAINED_TODO_SESSION_ID_LENGTH = 4096

type RetainedTodoDismissals = Record<string, number>

function readRetainedTodoDismissals(): RetainedTodoDismissals {
  const raw = readJson<unknown>(RETAINED_TODO_DISMISSALS_KEY)

  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) {
    return Object.create(null) as RetainedTodoDismissals
  }

  const valid = Object.entries(raw).filter(
    (entry): entry is [string, number] =>
      entry[0].length > 0 &&
      entry[0].length <= MAX_RETAINED_TODO_SESSION_ID_LENGTH &&
      typeof entry[1] === 'number' &&
      Number.isSafeInteger(entry[1]) &&
      entry[1] >= 0
  )

  return Object.assign(
    Object.create(null),
    Object.fromEntries(valid.slice(-MAX_RETAINED_TODO_DISMISSALS))
  ) as RetainedTodoDismissals
}

function retainedTodoScopeIds(sid: string, storedId = $storedIdByRuntime.get()[sid] ?? sid): string[] {
  return lineageAliases(storedId, $sessions.get())
}

function retainedTodoDismissedAt(sid: string, storedId?: string): number | undefined {
  const dismissals = readRetainedTodoDismissals()

  return retainedTodoScopeIds(sid, storedId).reduce<number | undefined>(
    (latest, id) => (dismissals[id] == null ? latest : Math.max(latest ?? 0, dismissals[id])),
    undefined
  )
}

const clearTimers = keyedTimeouts()

const hasSessionTodos = (map: Record<string, TodoItem[]>, sid: string): boolean => Object.hasOwn(map, sid)

const getSessionTodos = (map: Record<string, TodoItem[]>, sid: string): TodoItem[] | undefined =>
  hasSessionTodos(map, sid) ? map[sid] : undefined

function acceptRevision(sid: string, revision?: null | number): boolean {
  const revisions = $todoRevisionsBySession.get()
  const current = revisions[sid]

  // tool.start has no revision. Apply the merge locally and leave the
  // watermark alone so a later todo.updated / tool.complete can still win.
  if (revision == null) {
    return true
  }

  if (current != null && revision < current) {
    return false
  }

  if (current !== revision) {
    $todoRevisionsBySession.set({ ...revisions, [sid]: revision })
  }

  return true
}

function retainSessionTodos(sid: string, todos: TodoItem[], storedId?: string) {
  const current = $retainedTodosBySession.get()

  if (todos.length) {
    const revision = $todoRevisionsBySession.get()[sid]
    const dismissedAt = retainedTodoDismissedAt(sid, storedId)

    if (revision != null && dismissedAt != null && revision <= dismissedAt) {
      if (sid in current) {
        const { [sid]: _drop, ...rest } = current
        $retainedTodosBySession.set(rest)
      }

      return
    }

    $retainedTodosBySession.set({ ...current, [sid]: todos })
  } else if (sid in current) {
    const { [sid]: _drop, ...rest } = current
    $retainedTodosBySession.set(rest)
  }
}

/** Permanently dismiss this retained snapshot until a newer todo revision arrives. */
export function dismissRetainedTodos(sid: string): void {
  const retained = $retainedTodosBySession.get()[sid]
  const revision = $todoRevisionsBySession.get()[sid]

  if (!retained || revision == null) {
    return
  }

  const dismissals = readRetainedTodoDismissals()

  for (const id of retainedTodoScopeIds(sid)) {
    if (id.length === 0 || id.length > MAX_RETAINED_TODO_SESSION_ID_LENGTH) {
      continue
    }

    const previous = dismissals[id]
    delete dismissals[id]
    dismissals[id] = Math.max(previous ?? -1, revision)
  }

  const boundedEntries = Object.entries(dismissals).slice(-MAX_RETAINED_TODO_DISMISSALS)

  writeJson(RETAINED_TODO_DISMISSALS_KEY, Object.fromEntries(boundedEntries))
  retainSessionTodos(sid, [])
}

export function setSessionTodos(sid: string, todos: TodoItem[], revision?: null | number, storedId?: string) {
  if (!sid) {
    return
  }

  if (!acceptRevision(sid, revision)) {
    return
  }

  // An unversioned tool.start is optimistic, not a durable result.
  if (revision != null) {
    retainSessionTodos(sid, todos, storedId)
  }

  clearTimers.cancel(sid)
  $todosBySession.set({ ...$todosBySession.get(), [sid]: todos })

  if (!todoListActive(todos)) {
    clearTimers.schedule(sid, FINISHED_LINGER_MS, () => dropSessionTodos(sid, false))
  }
}

function dropSessionTodos(sid: string, forgetRevision: boolean) {
  clearTimers.cancel(sid)

  const map = $todosBySession.get()

  if (hasSessionTodos(map, sid)) {
    const { [sid]: _drop, ...rest } = map
    $todosBySession.set(rest)
  }

  if (forgetRevision) {
    const revisions = $todoRevisionsBySession.get()

    if (Object.hasOwn(revisions, sid)) {
      const { [sid]: _drop, ...rest } = revisions
      $todoRevisionsBySession.set(rest)
    }

    retainSessionTodos(sid, [])
  }
}

export function clearSessionTodos(sid: string) {
  dropSessionTodos(sid, true)
}

export function clearAllSessionTodos() {
  const ids = new Set([
    ...Object.keys($todosBySession.get()),
    ...Object.keys($todoRevisionsBySession.get()),
    ...Object.keys($retainedTodosBySession.get())
  ])

  for (const sid of ids) {
    clearSessionTodos(sid)
  }
}

// Drop a still-active todo list (any pending/in_progress item) — used at turn
// end, when an unfinished list means the turn stopped without a final `todo`
// update, so the "Tasks N/M" panel would otherwise stay pinned above the
// composer forever. A finished list is left untouched so its short linger
// still shows the last checkmark landing.
export function clearActiveSessionTodos(sid: string) {
  const todos = getSessionTodos($todosBySession.get(), sid)

  if (!todos || !todoListActive(todos)) {
    return
  }

  dropSessionTodos(sid, false)
}

/** Apply a session.resume/activate or todo.updated full snapshot. Idle
 * sessions keep the existing stale-active guard; running sessions restore the
 * active plan because the backend has proved that turn is still live. */
export function restoreSessionTodosFromSnapshot(sid: string, snapshot: unknown, running: boolean, storedId?: string) {
  const todos = parseTodos(snapshot)

  if (!sid || todos === null) {
    return
  }

  const revision = parseTodoRevision(snapshot)

  // An unused store serializes as {todos: [], revision: 0}. That is not a
  // real snapshot. Applying it would stamp watermark 0 and leave an empty
  // list in the map.
  if (todos.length === 0 && (revision == null || revision === 0)) {
    return
  }

  const visible = running ? todos : todosForHydration(todos)

  if (visible !== null) {
    setSessionTodos(sid, visible, revision, storedId)
  } else if (acceptRevision(sid, revision)) {
    if (revision != null) {
      retainSessionTodos(sid, todos, storedId)
    }

    dropSessionTodos(sid, false)
  }
}
