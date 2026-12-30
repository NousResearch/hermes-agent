import { QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen, within } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { queryClient } from '@/lib/query-client'
import { deferred } from '@/test/deferred'

import { paper, rows } from './agent-fixtures'
import { AgentsTab } from './agents-tab'

const market = vi.hoisted(() => ({
  installed: [] as { id: string; name: string; display_name: string; recalled?: string }[],
  names: [] as string[],
  connectionId: 'local',
  loading: false,
  error: null,
  chat: vi.fn(),
  add: vi.fn()
}))
vi.mock('./use-market-agents', () => ({ useMarketAgents: () => market }))

async function addedCard(...names: string[]) {
  return cardOf(names.map(name => ({ id: paper.name, name, display_name: `My ${name}` })))
}

async function cardOf(installed: typeof market.installed) {
  market.installed = installed
  market.names = installed.map(row => row.name)
  const scope = {
    profile: 'default',
    key: 'local',
    value: 'default',
    crossBackend: false,
    options: [],
    onChange: vi.fn()
  }
  render(
    <QueryClientProvider client={queryClient}>
      <MemoryRouter>
        <AgentsTab scope={scope} />
      </MemoryRouter>
    </QueryClientProvider>
  )
  fireEvent.click(await screen.findByRole('button', { name: 'Added 1' }))
  return within(screen.getByRole('article'))
}

beforeEach(() => {
  vi.resetAllMocks()
  vi.stubGlobal(
    'fetch',
    vi.fn(async () => Response.json(rows))
  )
})

afterEach(() => {
  queryClient.clear()
  vi.unstubAllGlobals()
})

it('starts chat with the sole renamed copy without a draft, and lets a failed dial be retried', async () => {
  const dial = deferred()
  market.chat.mockReturnValueOnce(dial.promise).mockResolvedValueOnce(undefined)
  const card = await addedCard('morning')
  expect(card.getByText('Added')).toBeTruthy()
  const chat = card.getByRole<HTMLButtonElement>('button', { name: `Start chat: ${paper.title}` })
  fireEvent.click(chat)
  expect(chat.disabled).toBe(true)
  expect(chat.getAttribute('aria-busy')).toBe('true')
  expect(card.getByRole('status').textContent).toContain(paper.title)
  fireEvent.click(chat)
  expect(market.chat.mock.calls).toEqual([['morning']])
  await act(async () => dial.reject(new Error('offline')))
  expect(card.getByRole('alert').textContent).toBe('Couldn’t open this agent.')
  await act(async () => {
    fireEvent.click(chat)
  })
  expect(market.chat.mock.calls).toEqual([['morning'], ['morning']])
  expect(card.queryByRole('alert')).toBeNull()
  expect(chat.disabled).toBe(false)
  expect(screen.queryByRole('dialog')).toBeNull()
  expect(market.add).not.toHaveBeenCalled()
  fireEvent.click(card.getByRole('button', { name: paper.title }))
  expect(screen.getByRole('dialog')).toBeTruthy()
})

it('opens details for a choice instead of guessing which copy to chat with', async () => {
  const card = await addedCard('morning', 'evening')
  const choose = card.getByRole('button', { name: `Choose: ${paper.title}` })
  expect(choose.getAttribute('aria-haspopup')).toBe('dialog')
  fireEvent.click(choose)
  expect(within(screen.getByRole('dialog')).getByRole('combobox', { name: 'Your copy' })).toBeTruthy()
  expect(market.chat).not.toHaveBeenCalled()
})

it('calls an agent removed only once every copy of it is', async () => {
  const copies = ['morning', 'evening'].map(name => ({ id: paper.name, name, display_name: name, recalled: 'Unsafe' }))
  const removed = await cardOf(copies)
  expect(removed.getByText('Removed')).toBeTruthy()
  expect(removed.getByRole('button', { name: `Details: ${paper.title}` })).toBeTruthy()
  cleanup()
  const mixed = await cardOf([copies[0], { ...copies[1], recalled: undefined }])
  expect(mixed.getByText('Added')).toBeTruthy()
  expect(mixed.queryByText('Removed')).toBeNull()
  expect(mixed.getByRole('button', { name: `Choose: ${paper.title}` })).toBeTruthy()
})
