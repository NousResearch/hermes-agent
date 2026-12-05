/**
 * Contract on the real desktop board: the card dragged by the user is marked by the
 * data-dragging attribute, and no opacity utility class is used on it.
 *
 * Fixture: two cards in the ready column, no edge. Only the kanban REST layer is mocked, as in board-dependency-layout.test.tsx.
 */
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { registerPluginLocales } from '@/i18n/plugin-i18n'

import type * as KanbanApi from './api'
import { $boardSlug, $dependencyLines } from './api'
import { KanbanBoardPage } from './board'
import { KANBAN_LOCALES } from './i18n'

let root: HTMLElement

const fixture = vi.hoisted(() => ({ board: null as unknown }))

vi.mock('./api', async importOriginal => ({
  ...(await importOriginal<typeof KanbanApi>()),
  fetchBoards: vi.fn(async () => ({
    boards: [{ name: 'Main', project_id: null, slug: 'main', total: 2 }],
    current: 'main'
  })),
  fetchBoard: vi.fn(async () => fixture.board),
  fetchOrchestration: vi.fn(async () => ({ default_assignee: '' })),
  fetchProfiles: vi.fn(async () => ({ profiles: [] }))
}))

const TITLES: Record<string, string> = { t_a: 'Alpha shipping', t_b: 'Bravo shipping' }

const boardOf = () => ({
  assignees: [],
  columns: [
    {
      name: 'ready',
      tasks: Object.keys(TITLES).map(id => ({ id, status: 'ready', tenant: null, title: TITLES[id] }))
    },
    { name: 'running', tasks: [] },
    { name: 'review', tasks: [] }
  ],
  edges: [],
  latest_event_id: 0,
  now: 0,
  tenants: []
})

let disposeLocales: () => void = () => undefined

beforeEach(() => {
  vi.useFakeTimers()
  fixture.board = boardOf()
  disposeLocales = registerPluginLocales('kanban', KANBAN_LOCALES)
  $dependencyLines.set('hover')
})

afterEach(() => {
  cleanup()
  disposeLocales()
  vi.useRealTimers()
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
  $boardSlug.set('')
  $dependencyLines.set('hover')
})

const advance = (ms: number) =>
  act(async () => {
    await vi.advanceTimersByTimeAsync(ms)
  })

const mount = async () => {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })

  root = render(
    <QueryClientProvider client={client}>
      <KanbanBoardPage />
    </QueryClientProvider>
  ).baseElement

  for (let i = 0; i < 50 && !screen.queryByText(TITLES.t_a); i++) {
    await advance(0)
  }

  expect(screen.queryByText(TITLES.t_a), 'the board must render its cards before the test acts').not.toBeNull()
}

const cardOf = (id: string) => screen.getByText(TITLES[id]).closest<HTMLElement>('[data-task-id]')!

const draggingIds = () =>
  [...root.querySelectorAll<HTMLElement>("[data-task-id][data-dragging='true']")].map(el => el.dataset.taskId ?? '')

// ---- Criterion 1: the drag source carries data-dragging ----

describe('drag criterion 1: the dragged card root carries data-dragging', () => {
  it('dragstart sets data-dragging="true" on the dragged card root only; dragend removes it', async () => {
    await mount()

    const source = cardOf('t_a')

    expect(source.getAttribute('data-dragging'), 'before any drag, no card carries data-dragging').toBeNull()

    fireEvent.dragStart(source, { dataTransfer: { setData: vi.fn(), setDragImage: vi.fn(), effectAllowed: '' } })

    expect(source.getAttribute('data-dragging'), 'the dragged card root must carry data-dragging="true"').toBe('true')
    expect(draggingIds(), 'during the drag, only the dragged card carries data-dragging').toEqual(['t_a'])

    fireEvent.dragEnd(source)

    expect(source.hasAttribute('data-dragging'), 'after dragend, the card root must not carry data-dragging').toBe(false)
    expect(draggingIds(), 'after dragend, no card carries data-dragging').toEqual([])
  })
})

// ---- Criterion 2: no utility opacity class on the dragged card ----

describe('drag criterion 2: the dragged card has no opacity utility class', () => {
  it('during the drag, the card root carries no class matching opacity-*', async () => {
    await mount()

    const source = cardOf('t_a')

    fireEvent.dragStart(source, { dataTransfer: { setData: vi.fn(), setDragImage: vi.fn(), effectAllowed: '' } })

    const opacityClasses = [...source.classList].filter(name => /^opacity-/.test(name))

    expect(opacityClasses, 'the dragged card must not use an opacity-* utility: the dimming is driven by the data-dragging attribute').toEqual([])
  })
})

// ---- Criterion 4: non-regression on the drag image order ----

describe('drag criterion 4: the drag image is snapshot before the source is dimmed', () => {
  it('setDragImage is called while data-dragging is still absent from the card root', async () => {
    await mount()

    const source = cardOf('t_a')
    const seenAtSnapshot: Array<string | null> = []
    const setDragImage = vi.fn(() => {
      seenAtSnapshot.push(source.getAttribute('data-dragging'))
    })

    fireEvent.dragStart(source, { dataTransfer: { setData: vi.fn(), setDragImage, effectAllowed: '' } })

    expect(setDragImage, 'the drag image must be snapshot exactly once on dragstart').toHaveBeenCalledTimes(1)
    expect(seenAtSnapshot, 'at the drag image snapshot, the card must not yet carry data-dragging (the ghost stays solid)').toEqual([null])
    expect(source.getAttribute('data-dragging'), 'once the snapshot is taken, the card carries data-dragging="true"').toBe('true')
  })
})
