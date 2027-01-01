import { atom, computed } from 'nanostores'

import { keyedTimeouts } from '@/lib/keyed-timeouts'
import { stableRecord } from '@/lib/stable-array'
import { latestSessionTodoSnapshot, parseTodoRevision, parseTodos, type TodoItem } from '@/lib/todos'

import { $sessions, lineageAliases } from './session'
import { $storedIdByRuntime } from './stored-id-by-runtime'

/**
 * Live todo list per runtime session, rendered by the composer status stack
 * (the inline transcript panel is gone). Fed from two places:
 *
 * - live `todo` tool events (use-message-stream)
 * - session snapshots that restore work in flight or finish a live list.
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
// clear and, because it's read back from history, resurrect on restart). A
// finished list can still supply the last checkmark for an existing panel.
// Returns null when there's nothing to restore (caller should clear).
export function todosForHydration(todos: readonly TodoItem[] | null): TodoItem[] | null {
  return todos && !todoListActive(todos) ? [...todos] : null
}

// Once a list finishes (every item completed/cancelled), the final state
// lingers just long enough to see the last checkmark land, then the group
// drops out of the stack on its own.
const FINISHED_LINGER_MS = 4_000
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

function retainSessionTodos(sid: string, todos: TodoItem[]) {
  const current = $retainedTodosBySession.get()

  if (todos.length) {
    $retainedTodosBySession.set({ ...current, [sid]: todos })
  } else if (sid in current) {
    const { [sid]: _drop, ...rest } = current
    $retainedTodosBySession.set(rest)
  }
}

function sameChecklist(live: readonly TodoItem[], todos: readonly TodoItem[]) {
  return (
    live.length === todos.length &&
    todos.every((item, index) => {
      const previous = live[index]

      return (
        item.id === previous.id &&
        item.content === previous.content &&
        item.status === previous.status &&
        item.parent === previous.parent
      )
    })
  )
}

export function setSessionTodos(sid: string, todos: TodoItem[], revision?: null | number) {
  if (!sid) {
    return
  }

  if (!acceptRevision(sid, revision)) {
    return
  }

  // An unversioned tool.start is optimistic, not a durable result.
  if (revision != null) {
    retainSessionTodos(sid, todos)
  }

  const finished = !todoListActive(todos)

  // The linger is for a live list's last checkmark. Resume and transcript
  // refresh can replay the same result, sometimes without its revision.
  // Keep it for review, but don't open a panel or restart its countdown.
  if (finished) {
    const live = getSessionTodos($todosBySession.get(), sid)

    if (!live?.length || sameChecklist(live, todos)) {
      return
    }
  }

  clearTimers.cancel(sid)
  $todosBySession.set({ ...$todosBySession.get(), [sid]: todos })

  if (finished) {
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
export function restoreSessionTodosFromSnapshot(sid: string, snapshot: unknown, running: boolean) {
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

  applySessionTodos(sid, todos, revision, running)
}

/** A paired tool result, even an empty legacy list, takes precedence over
 * optimistic arguments. Return whether the transcript supplied one. */
export function restoreSessionTodosFromHistory(sid: string, messages: readonly { parts?: unknown }[]): boolean {
  const snapshot = latestSessionTodoSnapshot(messages)

  if (!snapshot || !sid) {
    return false
  }

  applySessionTodos(sid, snapshot.todos, snapshot.revision, false)

  return true
}

function applySessionTodos(sid: string, todos: TodoItem[], revision: null | number, running: boolean) {
  const visible = running ? todos : todosForHydration(todos)

  if (visible?.length) {
    setSessionTodos(sid, visible, revision)
  } else if (acceptRevision(sid, revision)) {
    if (revision != null) {
      retainSessionTodos(sid, todos)
    }

    dropSessionTodos(sid, false)
  }
}
