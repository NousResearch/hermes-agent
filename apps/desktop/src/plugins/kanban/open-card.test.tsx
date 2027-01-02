/** What the board tells the user about a ready card nobody is assigned to, per what the gateway says. */
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

// Test harness supplies the host's locale registration, as plugin loading does.
import { registerPluginLocales } from '@/i18n/plugin-i18n'

import type * as KanbanApi from './api'
import { $boardSlug, fetchBoard } from './api'
import { KanbanBoardPage } from './board'
import { KANBAN_LOCALES } from './i18n'
import type { KanbanPool } from './types'

const TASK = { id: 't_1a2b3c', status: 'ready', title: 'Port the parser' }

let orchestration = { default_assignee: '' }

vi.mock('./api', async importOriginal => ({
  ...(await importOriginal<typeof KanbanApi>()),
  fetchBoard: vi.fn(),
  fetchBoards: vi.fn(async () => ({
    boards: [{ name: 'Main', slug: 'main', total: 1 }],
    current: 'main'
  })),
  fetchLog: vi.fn(async () => ({
    content: '',
    exists: false,
    size_bytes: 0,
    truncated: false
  })),
  fetchOrchestration: vi.fn(async () => orchestration),
  fetchProfiles: vi.fn(async () => ({ profiles: [] })),
  fetchTask: vi.fn(async () => ({
    comments: [],
    events: [],
    links: { children: [], parents: [] },
    runs: [],
    task: TASK
  }))
}))

let disposeLocales: () => void = () => undefined

beforeEach(() => {
  disposeLocales = registerPluginLocales('kanban', KANBAN_LOCALES)
})

afterEach(() => {
  cleanup()
  disposeLocales()
  orchestration = { default_assignee: '' }
  $boardSlug.set('')
})

async function openCardOn(board: { pool?: KanbanPool | null }) {
  vi.mocked(fetchBoard).mockResolvedValue({
    assignees: [],
    columns: [{ name: 'ready', tasks: [TASK] }],
    latest_event_id: 0,
    now: 0,
    tenants: [],
    ...board
  })
  const { baseElement } = render(
    <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
      <KanbanBoardPage />
    </QueryClientProvider>
  )

  const card = (await screen.findByText(TASK.title)).closest<HTMLElement>('[draggable="true"]')!
  await vi.waitFor(() => expect(card.textContent).toMatch(/free agent|no agent fits|won't run|unassigned|→/))
  const chip = card.textContent
  fireEvent.click(card)
  await screen.findByText('Assignee')

  return { chip, page: baseElement.textContent ?? '' }
}

const NEVER = /never run|won't run|No assignee, no run/

describe('a ready card without an assignee', () => {
  it('goes to the next free agent on a board with a pool, whatever the default assignee is', async () => {
    orchestration = { default_assignee: 'carol' }
    const { chip, page } = await openCardOn({
      pool: { members: ['alice', 'bob'], no_fit: [] }
    })

    expect(chip).toContain('next free agent')
    expect(chip).not.toContain('carol')
    expect(page).toContain('Ready: the next free agent takes this card.')
    expect(page).toContain('alice, bob')
    expect(page).not.toMatch(NEVER)
  })

  it('says so when no agent of the pool fits it', async () => {
    const { chip, page } = await openCardOn({
      pool: { members: ['alice'], no_fit: [TASK.id] }
    })

    expect(chip).toContain('no agent fits')
    expect(page).toContain("Ready, but no agent in this board's pool fits this card.")
    expect(page).not.toContain('takes this card.')
  })

  it('never runs on a board without a pool', async () => {
    const { chip, page } = await openCardOn({ pool: null })

    expect(chip).toContain("won't run")
    expect(page).toContain('Ready, but unassigned — this card will never run.')
    expect(page).toContain('No assignee, no run.')
  })

  it('claims neither when an older gateway does not say whether there is a pool', async () => {
    const { chip, page } = await openCardOn({})

    expect(chip).toContain('unassigned')
    expect(page).toContain('If this board has an agent pool, its next free agent takes the card. Otherwise it waits')
    expect(page).not.toMatch(NEVER)
  })
})
