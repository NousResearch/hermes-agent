import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, expect, it } from 'vitest'

import type { TodoItem } from '@/lib/todos'
import { $backgroundStatusBySession } from '@/store/composer-status'
import { $goalsBySession } from '@/store/goals'
import { $sessionControlBySession } from '@/store/session-control'
import { $subagentsBySession, upsertSubagent } from '@/store/subagents'
import {
  $todosBySession,
  clearActiveSessionTodos,
  clearSessionTodos,
  restoreSessionTodosFromSnapshot,
  setSessionTodos
} from '@/store/todos'

import { QueuePanel } from '../queue-panel'

import { ComposerStatusStack } from './index'

const noop = () => {}

const queue = (parked: boolean) => (
  <QueuePanel
    busy
    editingId={null}
    entries={[{ attachments: [], id: 'queued', queuedAt: 1, text: 'Queued request' }]}
    onDelete={noop}
    onEdit={noop}
    onResume={noop}
    onSendNow={noop}
    parked={parked}
  />
)

const stack = (parked = false) => (
  <MemoryRouter initialEntries={['/settings']}>
    <ComposerStatusStack queue={queue(parked)} sessionId="owner" />
  </MemoryRouter>
)

/** A chat with no queue, so the plan is the only section under test. */
const visit = (sessionId = 'owner') => (
  <MemoryRouter initialEntries={['/settings']}>
    <ComposerStatusStack queue={null} sessionId={sessionId} />
  </MemoryRouter>
)

/** One finished row, the running item and one still waiting: the shape that used to unfold. */
const plan: TodoItem[] = [
  { content: 'Finished task', id: 'done', status: 'completed' },
  { content: 'Running task', id: 'now', status: 'in_progress' },
  { content: 'Later task', id: 'later', status: 'pending' }
]

afterEach(() => {
  cleanup()
  $backgroundStatusBySession.set({})
  $goalsBySession.set({})
  $sessionControlBySession.set({})
  $subagentsBySession.set({})
  $todosBySession.set({})
  clearSessionTodos('owner')
})

it('offers an expanded read-only checklist from an idle session, without a running spinner', () => {
  restoreSessionTodosFromSnapshot(
    'owner',
    {
      revision: 3,
      todos: [
        { id: 'one', content: 'Already done', status: 'completed' },
        { id: 'two', content: 'Still open', status: 'in_progress' }
      ]
    },
    false
  )
  render(stack())

  const review = screen.getByRole('button', { name: /Previous tasks 1\/2/ })
  expect(review.getAttribute('aria-expanded')).toBe('true')
  expect(screen.getByText('Still open')).toBeTruthy()
  expect(screen.queryByLabelText('Running')).toBeNull()
  fireEvent.click(review)
  expect(screen.queryByText('Still open')).toBeNull()
  fireEvent.click(review)
  expect(screen.getByText('Still open')).toBeTruthy()
})

it('keeps the checklist visible when the live list retires at turn end', () => {
  setSessionTodos('owner', [{ id: 'todo', content: 'Retained task', status: 'in_progress' }], 1)
  render(stack())
  expect(screen.getByText('Retained task')).toBeTruthy()

  act(() => clearActiveSessionTodos('owner'))

  expect(screen.getByRole('button', { name: /Previous tasks 0\/1/ }).getAttribute('aria-expanded')).toBe('true')
  expect(screen.getByText('Retained task')).toBeTruthy()
  expect(screen.queryByLabelText('Running')).toBeNull()
})

it('starts a running chat folded onto its active task', () => {
  $todosBySession.set({ owner: plan })
  render(visit())

  const header = screen.getByRole('button', { name: /Tasks 1\/3/ })
  expect(header.getAttribute('aria-expanded')).toBe('false')
  expect(screen.getByText('Running task')).toBeTruthy()
  expect(screen.queryByText('Finished task')).toBeNull()
  expect(screen.queryByText('Later task')).toBeNull()
})

it('folds a parent step and its running subtask onto only the subtask', () => {
  // A nested plan leaves both the parent phase and its active subtask in progress.
  $todosBySession.set({
    owner: [
      { content: 'Parent phase', id: 'phase', status: 'in_progress' },
      { content: 'Active subtask', id: 'sub', parent: 'phase', status: 'in_progress' },
      { content: 'Pending subtask', id: 'sub-later', parent: 'phase', status: 'pending' }
    ]
  })
  render(visit())

  const header = screen.getByRole('button', { name: /Tasks 0\/3/ })
  const section = header.closest<HTMLElement>('[data-slot="status-section"]')!
  expect(section.querySelectorAll('[data-slot="status-row"]')).toHaveLength(1)
  expect(header.getAttribute('aria-expanded')).toBe('false')
  expect(screen.getByText('Active subtask')).toBeTruthy()
  expect(screen.queryByText('Parent phase')).toBeNull()

  // Expanding still lists every task, and the header count never changed.
  fireEvent.click(header)
  expect(header.getAttribute('aria-expanded')).toBe('true')
  expect(section.querySelectorAll('[data-slot="status-row"]')).toHaveLength(3)
  expect(screen.getByText('Parent phase')).toBeTruthy()
  expect(screen.getByText('Active subtask')).toBeTruthy()
  expect(screen.getByText('Pending subtask')).toBeTruthy()
})

it('shows only the last running task when a flat plan has several in progress', () => {
  $todosBySession.set({
    owner: [
      { content: 'First running task', id: 'flat-a', status: 'in_progress' },
      { content: 'Waiting task', id: 'flat-b', status: 'pending' },
      { content: 'Second running task', id: 'flat-c', status: 'in_progress' }
    ]
  })
  render(visit())

  const header = screen.getByRole('button', { name: /Tasks 0\/3/ })
  const section = header.closest<HTMLElement>('[data-slot="status-section"]')!
  expect(section.querySelectorAll('[data-slot="status-row"]')).toHaveLength(1)
  expect(header.getAttribute('aria-expanded')).toBe('false')
  expect(screen.getByText('Second running task')).toBeTruthy()
  expect(screen.queryByText('First running task')).toBeNull()

  fireEvent.click(header)
  expect(section.querySelectorAll('[data-slot="status-row"]')).toHaveLength(3)
  expect(screen.getByText('First running task')).toBeTruthy()
  expect(screen.getByText('Second running task')).toBeTruthy()
})

it('keeps a folded plan folded as its tasks progress and grow', () => {
  $todosBySession.set({ owner: plan })
  render(visit())

  act(() =>
    $todosBySession.set({
      owner: plan.map(todo => ({
        ...todo,
        status: todo.id === 'later' ? ('in_progress' as const) : ('completed' as const)
      }))
    })
  )

  expect(screen.getByRole('button', { name: /Tasks 2\/3/ }).getAttribute('aria-expanded')).toBe('false')
  expect(screen.getByText('Later task')).toBeTruthy()
  expect(screen.queryByText('Running task')).toBeNull()

  act(() =>
    $todosBySession.set({
      owner: [
        ...plan.map(todo => ({ ...todo, status: 'completed' as const })),
        { content: 'New task', id: 'new', status: 'in_progress' as const }
      ]
    })
  )

  expect(screen.getByRole('button', { name: /Tasks 3\/4/ }).getAttribute('aria-expanded')).toBe('false')
  expect(screen.getByText('New task')).toBeTruthy()
  expect(screen.queryByText('Finished task')).toBeNull()
})

it('opens the whole plan on press and stays open until it is pressed again', () => {
  $todosBySession.set({ owner: plan })
  render(visit())

  // The header is a real button: Enter/Space activate it, and aria-expanded carries the state.
  const header = screen.getByRole('button', { name: /Tasks 1\/3/ })
  expect(header.getAttribute('type')).toBe('button')
  fireEvent.click(header)
  expect(header.getAttribute('aria-expanded')).toBe('true')
  for (const { content } of plan) {
    expect(screen.getAllByText(content)).toHaveLength(1)
  }

  // A progress tick while the plan is open never folds it back.
  act(() =>
    $todosBySession.set({
      owner: [...plan, { content: 'New task', id: 'new', status: 'in_progress' as const }]
    })
  )
  const open = screen.getByRole('button', { name: /Tasks 1\/4/ })
  expect(open.getAttribute('aria-expanded')).toBe('true')
  expect(screen.getByText('Finished task')).toBeTruthy()

  fireEvent.click(open)
  expect(open.getAttribute('aria-expanded')).toBe('false')
  expect(screen.getByText('New task')).toBeTruthy()
  expect(screen.queryByText('Finished task')).toBeNull()
})

it('folds the plan again when the chat is reopened', () => {
  $todosBySession.set({ owner: plan, visitor: plan })
  const view = render(visit('owner'))

  fireEvent.click(screen.getByRole('button', { name: /Tasks 1\/3/ }))
  expect(screen.getByText('Finished task')).toBeTruthy()

  view.rerender(visit('visitor'))
  expect(screen.getByRole('button', { name: /Tasks 1\/3/ }).getAttribute('aria-expanded')).toBe('false')
  expect(screen.queryByText('Finished task')).toBeNull()
  expect(screen.getByText('Running task')).toBeTruthy()

  view.rerender(visit('owner'))
  expect(screen.getByRole('button', { name: /Tasks 1\/3/ }).getAttribute('aria-expanded')).toBe('false')
  expect(screen.queryByText('Finished task')).toBeNull()
})

it('shows only the running todo and keeps other groups closed as activity arrives', () => {
  $todosBySession.set({ owner: [{ id: 'todo', content: 'Visible todo', status: 'in_progress' }] })
  $goalsBySession.set({ owner: { status: 'active', title: 'Hidden legacy goal', updatedAt: 1 } })
  $backgroundStatusBySession.set({
    owner: [{ id: 'process', type: 'background', state: 'running', title: 'Background process' }]
  })
  upsertSubagent('owner', { subagent_id: 'worker', goal: 'Worker task' })
  const view = render(stack())

  expect(screen.getByText('Visible todo')).toBeTruthy()
  expect(screen.getByRole('button', { name: /Tasks 0\/1/ }).getAttribute('aria-expanded')).toBe('false')
  for (const text of ['Hidden legacy goal', 'Background process', 'Worker task', 'Queued request']) {
    expect(screen.queryByText(text)).toBeNull()
  }

  act(() => upsertSubagent('owner', { subagent_id: 'worker', text: 'Progress arrived' }, false, 'subagent.progress'))
  view.rerender(stack(true))
  expect(screen.queryByText('Worker task')).toBeNull()
  expect(screen.queryByText('Queued request')).toBeNull()

  const header = screen.getByRole('button', { name: /1 Subagent/ })
  fireEvent.click(header)
  expect(screen.getByText('Worker task')).toBeTruthy()
  expect(screen.getByText('Progress arrived')).toBeTruthy()
  view.rerender(stack(false))
  expect(screen.getByText('Worker task')).toBeTruthy()
})

it('starts structured goals collapsed and preserves manual queue expansion when parked', () => {
  $sessionControlBySession.set({
    owner: {
      capability: 'supported',
      error: null,
      loading: false,
      pendingAction: null,
      snapshot: {
        goal: {
          title: 'Structured goal',
          status: 'active',
          max_turns: 20,
          turns_used: 1,
          subgoals: ['Criterion'],
          gates: [],
          contract: { outcome: '', verification: '', boundaries: '', constraints: '', stop_when: '' }
        },
        heartbeat: null,
        loop: null,
        revision: '1',
        updated_at: 1
      }
    }
  })
  const view = render(stack())
  const goal = screen.getByRole('button', { name: /Goal active/ })
  expect(goal.getAttribute('aria-expanded')).toBe('false')
  expect(screen.queryByText('Criterion')).toBeNull()
  fireEvent.click(goal)
  expect(screen.getByText('Criterion')).toBeTruthy()

  const queued = screen.getByRole('button', { name: /1 queued/i })
  fireEvent.click(queued)
  expect(screen.getByText('Queued request')).toBeTruthy()
  view.rerender(stack(true))
  expect(screen.getByText('Queued request')).toBeTruthy()
})
