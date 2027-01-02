/**
 * Pins the hook the content-visibility rule depends on: every kanban card root carries the
 * `kanban-card` class, and the activity ring (`span.kanban-arc`) of a running card stays inside
 * that root.
 */
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { registerPluginLocales } from '@/i18n/plugin-i18n'

import type * as KanbanApi from './api'
import { $boardSlug } from './api'
import { KanbanBoardPage } from './board'
import { KANBAN_LOCALES } from './i18n'

vi.mock('./api', async importOriginal => ({
  ...(await importOriginal<typeof KanbanApi>()),
  fetchBoards: vi.fn(async () => ({
    boards: [{ name: 'Main', project_id: null, slug: 'main', total: 3 }],
    current: 'main'
  })),
  fetchBoard: vi.fn(async () => ({
    assignees: [],
    columns: [
      {
        name: 'ready',
        tasks: [
          { id: 't_1a2b3c', status: 'ready', tenant: null, title: 'Ready card one' },
          { id: 't_4d5e6f', status: 'ready', tenant: null, title: 'Ready card two' }
        ]
      },
      {
        name: 'running',
        tasks: [{ id: 't_7a8b9c', status: 'running', tenant: null, title: 'Running card', last_heartbeat_at: null }]
      }
    ],
    latest_event_id: 0,
    now: 0,
    tenants: []
  })),
  fetchOrchestration: vi.fn(async () => ({ default_assignee: '' })),
  fetchProfiles: vi.fn(async () => ({ profiles: [] }))
}))

const renderBoard = () =>
  render(
    <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
      <KanbanBoardPage />
    </QueryClientProvider>
  )

const tileOf = (title: string) => screen.getByText(title).closest<HTMLElement>('[draggable="true"]')!

let disposeLocales: () => void = () => undefined

beforeEach(() => {
  disposeLocales = registerPluginLocales('kanban', KANBAN_LOCALES)
})

afterEach(() => {
  cleanup()
  disposeLocales()
  $boardSlug.set('')
})

describe('kanban card root', () => {
  it('gives every card root the kanban-card class', async () => {
    const { container } = renderBoard()

    await screen.findByText('Ready card one')
    await screen.findByText('Ready card two')
    await screen.findByText('Running card')

    const roots = Array.from(container.querySelectorAll<HTMLElement>('[draggable="true"]'))

    expect(roots.length, `expected exactly 3 card roots, got ${roots.length}`).toBe(3)

    for (const root of roots) {
      expect(
        root.classList.contains('kanban-card'),
        `card root "${root.textContent?.slice(0, 40)}" must carry the class kanban-card`
      ).toBe(true)
    }
  })

  it('gives every element carrying data-task-id the kanban-card class', async () => {
    const { container } = renderBoard()

    await screen.findByText('Ready card one')
    await screen.findByText('Ready card two')
    await screen.findByText('Running card')

    const cards = Array.from(container.querySelectorAll<HTMLElement>('[data-task-id]'))

    expect(cards.length, `expected exactly 3 elements with data-task-id, got ${cards.length}`).toBe(3)

    for (const card of cards) {
      expect(
        card.classList.contains('kanban-card'),
        `element with data-task-id "${card.dataset.taskId}" must carry the class kanban-card`
      ).toBe(true)
    }
  })

  it('renders the activity ring inside the kanban-card root of a running card', async () => {
    renderBoard()

    await screen.findByText('Running card')

    const root = tileOf('Running card')
    const arc = root.querySelector('span.kanban-arc')

    expect(arc, 'a running card with a live agent must render a span.kanban-arc inside its root').not.toBeNull()
    expect(
      arc?.closest('.kanban-card'),
      'the span.kanban-arc must sit inside an element carrying the class kanban-card'
    ).toBe(root)
  })
})
