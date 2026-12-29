/**
 * A long column is a plain list: every card is in the page, and the page's own scrolling does the rest.
 * Mounting only the cards near the screen was tried and taken out. Chrome loses the pointer's place on the
 * scroll bar when a column's height changes during a drag, and keeping the reader's place by script lost it
 * in other cases.
 */
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

// Test harness supplies the host's locale registration, as plugin loading does.
import { registerPluginLocales } from '@/i18n/plugin-i18n'

import type * as KanbanApi from './api'
import { boardKey } from './api'
import { KanbanBoardPage } from './board'
import { KANBAN_LOCALES } from './i18n'

const board = (from: number, to: number) => ({
  assignees: [],
  columns: [
    {
      name: 'done',
      tasks: Array.from({ length: to - from }, (_, n) => ({
        id: `t_${from + n}`,
        status: 'done',
        title: `card ${from + n}`
      }))
    }
  ],
  latest_event_id: 1,
  now: 0,
  tenants: []
})

vi.mock('./api', async importOriginal => ({
  ...(await importOriginal<typeof KanbanApi>()),
  fetchBoard: vi.fn(async () => board(0, 41)),
  fetchBoards: vi.fn(async () => ({ boards: [{ name: 'Main', slug: 'main', total: 1 }], current: 'main' })),
  fetchOrchestration: vi.fn(async () => ({ default_assignee: '' })),
  fetchProfiles: vi.fn(async () => ({ profiles: [] }))
}))

let client = new QueryClient()
let disposeLocales: () => void = () => undefined

beforeEach(() => {
  client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  disposeLocales = registerPluginLocales('kanban', KANBAN_LOCALES)
  // jsdom has no layout; a list that mounts by position needs sizes to draw anything at all.
  vi.spyOn(HTMLElement.prototype, 'offsetHeight', 'get').mockReturnValue(100)
  vi.spyOn(HTMLElement.prototype, 'offsetWidth', 'get').mockReturnValue(256)
})

afterEach(() => {
  cleanup()
  disposeLocales()
  vi.restoreAllMocks()
})

const cards = () => screen.queryAllByText(/^card \d+$/)

async function openBoard() {
  render(
    <QueryClientProvider client={client}>
      <KanbanBoardPage />
    </QueryClientProvider>
  )
  await screen.findByText('card 0')
}

const show = (from: number, to: number) =>
  act(async () => {
    client.setQueryData(boardKey('local', '', false), board(from, to))
    // The query client tells its readers on the next tick.
    await new Promise(resolve => setTimeout(resolve, 0))
  })

it('holds every card of a long column, so the scroll bar covers all of it, and never scrolls it itself', async () => {
  const scrolled = vi.spyOn(Element.prototype, 'scrollTop', 'set')

  await openBoard()
  await show(0, 400)
  await show(1, 400)

  expect(cards()).toHaveLength(399)
  expect(scrolled).not.toHaveBeenCalled()
})

it('keeps the cards being read in place, not redrawn, when a column goes from 41 cards to 40 and back', async () => {
  await openBoard()

  const read = screen.getByText('card 3')

  await show(1, 41)
  expect(screen.getByText('card 3')).toBe(read)

  await show(0, 41)
  expect(screen.getByText('card 3')).toBe(read)
})

it('keeps an open card menu when another card leaves or joins its column', async () => {
  await openBoard()
  fireEvent.contextMenu(screen.getByText('card 3'))

  const menu = await screen.findByRole('menu')

  await show(1, 41)
  expect(screen.getByRole('menu')).toBe(menu)

  await show(0, 41)
  expect(screen.getByRole('menu')).toBe(menu)
})
