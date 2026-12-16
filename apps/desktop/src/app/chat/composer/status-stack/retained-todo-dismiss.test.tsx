import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import {
  $todosBySession,
  clearSessionTodos,
  dismissRetainedTodos,
  restoreSessionTodosFromSnapshot
} from '@/store/todos'

import { ComposerStatusStack } from './index'

const snapshot = {
  revision: 2,
  todos: [
    { content: 'Finished step', id: 'one', status: 'completed' },
    { content: 'Unfinished step', id: 'two', status: 'in_progress' }
  ]
}

const stack = () => (
  <MemoryRouter>
    <ComposerStatusStack queue={<div data-testid="queue" />} sessionId="owner" />
  </MemoryRouter>
)

beforeEach(() => {
  window.localStorage.clear()
})

afterEach(() => {
  cleanup()
  $todosBySession.set({})
  clearSessionTodos('owner')
  window.localStorage.clear()
  vi.useRealTimers()
})

it('offers a Dismiss control on the retained previous-tasks checklist', () => {
  restoreSessionTodosFromSnapshot('owner', snapshot, false)
  render(stack())

  expect(screen.getByRole('button', { name: /Previous tasks 1\/2/ })).toBeTruthy()
  expect(screen.getByRole('button', { name: 'Dismiss' })).toBeTruthy()
})

it('keeps a dismissed checklist hidden when its old snapshot is restored again', () => {
  restoreSessionTodosFromSnapshot('owner', snapshot, false)
  render(stack())

  fireEvent.click(screen.getByRole('button', { name: 'Dismiss' }))
  expect(screen.queryByRole('button', { name: /Previous tasks/ })).toBeNull()

  // Switching away and back rehydrates the same immutable historical result.
  act(() => {
    clearSessionTodos('owner')
    restoreSessionTodosFromSnapshot('owner', snapshot, false)
  })

  expect(screen.queryByRole('button', { name: /Previous tasks/ })).toBeNull()
})

it('keeps dismissed tasks hidden on cold resume before the runtime is bound', () => {
  restoreSessionTodosFromSnapshot('stored', snapshot, false)
  dismissRetainedTodos('stored')
  clearSessionTodos('stored')

  restoreSessionTodosFromSnapshot('owner', snapshot, false, 'stored')
  render(stack())

  expect(screen.queryByRole('button', { name: /Previous tasks/ })).toBeNull()
})

it('shows a new checklist after the agent writes a strictly newer revision', () => {
  restoreSessionTodosFromSnapshot('owner', snapshot, false)
  render(stack())

  fireEvent.click(screen.getByRole('button', { name: 'Dismiss' }))

  act(() => {
    clearSessionTodos('owner')
    restoreSessionTodosFromSnapshot(
      'owner',
      {
        revision: 3,
        todos: [
          { content: 'Finished step', id: 'one', status: 'completed' },
          { content: 'New step', id: 'three', status: 'in_progress' }
        ]
      },
      false
    )
  })

  expect(screen.getByRole('button', { name: /Previous tasks 1\/2/ })).toBeTruthy()
})

it('does not persist a dismissal for an overlong session id', () => {
  const sessionId = 's'.repeat(4097)
  restoreSessionTodosFromSnapshot(sessionId, snapshot, false)

  dismissRetainedTodos(sessionId)

  expect(window.localStorage.getItem('hermes.desktop.retainedTodoDismissals.v1')).toBe('{}')
  clearSessionTodos(sessionId)
})
