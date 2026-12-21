import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { TodoItem } from '@/lib/todos'

import {
  $retainedTodosBySession,
  $todoRevisionsBySession,
  $todosBySession,
  clearActiveSessionTodos,
  clearSessionTodos,
  restoreSessionTodosFromSnapshot,
  setSessionTodos,
  todosForHydration
} from './todos'

const todo = (id: string, status: TodoItem['status']): TodoItem => ({ content: `task ${id}`, id, status })

describe('setSessionTodos finished-list auto-clear', () => {
  beforeEach(() => {
    vi.useFakeTimers()
  })

  afterEach(() => {
    clearSessionTodos('s1')
    vi.useRealTimers()
  })

  it('keeps an in-flight list indefinitely', () => {
    setSessionTodos('s1', [todo('a', 'completed'), todo('b', 'in_progress')])

    vi.advanceTimersByTime(60_000)

    expect($todosBySession.get().s1).toHaveLength(2)
  })

  it('drops the list shortly after every item completes', () => {
    setSessionTodos('s1', [todo('a', 'in_progress'), todo('b', 'pending')])
    setSessionTodos('s1', [todo('a', 'completed'), todo('b', 'cancelled')])

    expect($todosBySession.get().s1).toHaveLength(2)

    vi.advanceTimersByTime(5_000)

    expect($todosBySession.get().s1).toBeUndefined()
  })

  it('clears finished lists for session ids that collide with object prototype keys', () => {
    setSessionTodos('toString', [todo('a', 'in_progress')])
    setSessionTodos('toString', [todo('a', 'completed')])
    expect(Object.hasOwn($todosBySession.get(), 'toString')).toBe(true)

    vi.advanceTimersByTime(5_000)

    expect(Object.hasOwn($todosBySession.get(), 'toString')).toBe(false)
  })

  it('cancels the pending clear when a new active list arrives', () => {
    setSessionTodos('s1', [todo('a', 'in_progress')])
    setSessionTodos('s1', [todo('a', 'completed')])
    vi.advanceTimersByTime(2_000)

    // The next turn starts a fresh plan before the linger expires.
    setSessionTodos('s1', [todo('a', 'completed'), todo('b', 'pending')])
    vi.advanceTimersByTime(60_000)

    expect($todosBySession.get().s1).toHaveLength(2)
  })
})

describe('clearActiveSessionTodos (turn-end cleanup)', () => {
  beforeEach(() => {
    vi.useFakeTimers()
  })

  afterEach(() => {
    clearSessionTodos('s1')
    vi.useRealTimers()
  })

  it('drops a still-active list when the turn has ended', () => {
    setSessionTodos('s1', [todo('a', 'completed'), todo('b', 'in_progress')])

    clearActiveSessionTodos('s1')

    expect($todosBySession.get().s1).toBeUndefined()
  })

  it('leaves a finished list to its normal linger instead of clearing immediately', () => {
    setSessionTodos('s1', [todo('a', 'in_progress')])
    setSessionTodos('s1', [todo('a', 'completed')])

    clearActiveSessionTodos('s1')

    expect($todosBySession.get().s1).toHaveLength(1)
    vi.advanceTimersByTime(5_000)
    expect($todosBySession.get().s1).toBeUndefined()
  })

  it('is a no-op when the session has no todos', () => {
    clearActiveSessionTodos('s1')

    expect($todosBySession.get().s1).toBeUndefined()
  })

  it('ignores an inherited prototype key on an empty map', () => {
    expect(() => clearActiveSessionTodos('toString')).not.toThrow()
    expect(Object.hasOwn($todosBySession.get(), 'toString')).toBe(false)
  })
})

describe('todosForHydration (stale-active guard on restore)', () => {
  it('does not restore an active list (stale after a completed turn)', () => {
    expect(todosForHydration([todo('a', 'completed'), todo('b', 'in_progress')])).toBeNull()
    expect(todosForHydration([todo('a', 'pending')])).toBeNull()
  })

  it('accepts a finished list that can settle a live panel', () => {
    const finished = [todo('a', 'completed'), todo('b', 'cancelled')]

    expect(todosForHydration(finished)).toEqual(finished)
  })

  it('returns null when there is nothing stored', () => {
    expect(todosForHydration(null)).toBeNull()
  })
})

describe('revisioned snapshots', () => {
  beforeEach(() => {
    vi.useFakeTimers()
    clearSessionTodos('s1')
  })

  afterEach(() => {
    clearSessionTodos('s1')
    vi.useRealTimers()
  })

  it('rejects a snapshot older than the latest live update', () => {
    setSessionTodos('s1', [todo('new', 'in_progress')], 5)
    setSessionTodos('s1', [todo('old', 'pending')], 4)

    expect($todosBySession.get().s1?.[0]?.id).toBe('new')
    expect($todoRevisionsBySession.get().s1).toBe(5)
  })

  it('restores an active snapshot only while the session is running', () => {
    const snapshot = { revision: 7, todos: [todo('active', 'in_progress')] }

    restoreSessionTodosFromSnapshot('s1', snapshot, false)
    expect($todosBySession.get().s1).toBeUndefined()

    restoreSessionTodosFromSnapshot('s1', snapshot, true)
    expect($todosBySession.get().s1?.[0]?.id).toBe('active')
  })

  it.each([false, true])('keeps a finished snapshot in history on reopen (running: %s)', running => {
    const saved = [todo('a', 'completed'), todo('b', 'cancelled')]
    restoreSessionTodosFromSnapshot('s1', { revision: 7, todos: saved }, running)

    expect($retainedTodosBySession.get().s1).toEqual(saved)
    expect($todosBySession.get().s1).toBeUndefined()
    setSessionTodos('s1', [todo('old', 'pending')], 6)
    expect($todosBySession.get().s1).toBeUndefined()
  })

  it('does not extend or replay the final checkmark when the same snapshot arrives again', () => {
    const completed = [todo('a', 'completed')]
    setSessionTodos('s1', [todo('a', 'in_progress')], 1)
    setSessionTodos('s1', completed, 2)

    vi.advanceTimersByTime(3_000)
    restoreSessionTodosFromSnapshot('s1', { revision: 2, todos: completed }, true)
    vi.advanceTimersByTime(900)
    expect($todosBySession.get().s1).toEqual(completed)

    vi.advanceTimersByTime(200)
    expect($todosBySession.get().s1).toBeUndefined()
    restoreSessionTodosFromSnapshot('s1', { revision: 2, todos: completed }, false)
    expect($todosBySession.get().s1).toBeUndefined()
    expect($retainedTodosBySession.get().s1).toEqual(completed)
  })

  it('shows a changed final status for its own full linger', () => {
    setSessionTodos('s1', [todo('a', 'in_progress')], 1)
    setSessionTodos('s1', [todo('a', 'completed')], 2)
    vi.advanceTimersByTime(3_000)

    const changed = [todo('a', 'cancelled')]
    restoreSessionTodosFromSnapshot('s1', { revision: 3, todos: changed }, true)

    vi.advanceTimersByTime(3_900)
    expect($todosBySession.get().s1).toEqual(changed)
    vi.advanceTimersByTime(200)
    expect($todosBySession.get().s1).toBeUndefined()
  })

  it('keeps an idle snapshot available for review without reviving live work', () => {
    const saved = [todo('a', 'completed'), todo('b', 'in_progress')]
    restoreSessionTodosFromSnapshot('s1', { revision: 7, todos: saved }, false)

    expect($todosBySession.get().s1).toBeUndefined()
    expect($retainedTodosBySession.get().s1).toEqual(saved)

    restoreSessionTodosFromSnapshot('s1', { revision: 6, todos: [todo('old', 'pending')] }, false)
    expect($retainedTodosBySession.get().s1).toEqual(saved)

    restoreSessionTodosFromSnapshot('s1', { revision: 8, todos: [] }, false)
    expect($retainedTodosBySession.get().s1).toBeUndefined()
  })

  it('applies an unversioned update after a revisioned snapshot (tool.start merge)', () => {
    setSessionTodos('s1', [todo('a', 'pending'), todo('b', 'pending')], 5)
    setSessionTodos('s1', [todo('a', 'completed'), todo('b', 'pending')])

    expect($todosBySession.get().s1?.[0]?.status).toBe('completed')
    expect($todoRevisionsBySession.get().s1).toBe(5)
  })

  it('does not stamp a watermark from an unused empty snapshot', () => {
    restoreSessionTodosFromSnapshot('s1', { revision: 0, todos: [] }, true)

    expect($todosBySession.get().s1).toBeUndefined()
    expect($todoRevisionsBySession.get().s1).toBeUndefined()

    setSessionTodos('s1', [todo('a', 'in_progress')])
    expect($todosBySession.get().s1?.[0]?.id).toBe('a')
  })
})
