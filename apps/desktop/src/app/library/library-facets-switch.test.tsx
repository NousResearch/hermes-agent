import { act, cleanup, render, screen, waitFor } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import type { HermesConnection } from '@/global'
import { _resetItemIndexForTests } from '@/store/item-index'
import { $activeGatewayProfile } from '@/store/profile'
import { $connection } from '@/store/session'
import { $shellChoice } from '@/store/shell-variant'

import { LibraryPage } from './library-page'

const listAllProfileSessions = vi.hoisted(() => vi.fn())
const getSessionMessages = vi.hoisted(() => vi.fn())

vi.mock('@/hermes', async () => ({
  ...(await vi.importActual('@/hermes')),
  listAllProfileSessions,
  getSessionMessages
}))

// Two machines, each with one chat: the local one holds an uploaded sheet, the remote one a report.
const CHATS: Record<string, { session: object; messages: object[] }> = {
  local: {
    session: { id: 'local-chat', title: 'Budget', profile: 'default', last_active: 10, message_count: 2 },
    messages: [
      { role: 'user', timestamp: 1, content: '@file:/work/budget.xlsx\n\nSummarize this sheet' },
      { role: 'tool', timestamp: 2, content: JSON.stringify({ path: '/work/unrelated.pdf' }) },
      { role: 'assistant', timestamp: 3, content: 'Saved the summary to /work/summary.pdf' }
    ]
  },
  remote: {
    session: {
      id: 'remote-chat',
      title: 'Ops',
      profile: 'ops',
      connection_id: 'homelab',
      last_active: 20,
      message_count: 1
    },
    messages: [{ role: 'assistant', timestamp: 5, content: 'Wrote /srv/ops-report.pdf' }]
  }
}

const side = () => ($connection.get()?.connectionId === 'homelab' ? 'remote' : 'local')

beforeEach(() => {
  $shellChoice.set(true)
  listAllProfileSessions.mockImplementation(async () => ({ sessions: [CHATS[side()]!.session] }))
  getSessionMessages.mockImplementation(async (id: string) => ({
    session_id: id,
    messages: CHATS[id === 'remote-chat' ? 'remote' : 'local']!.messages
  }))
  vi.stubGlobal('hermesDesktop', { api: vi.fn().mockResolvedValue({}) })
})

afterEach(() => {
  cleanup()
  $connection.set(null)
  $activeGatewayProfile.set('default')
  $shellChoice.set(null)
  vi.clearAllMocks()
  vi.unstubAllGlobals()
  window.localStorage.clear()
  _resetItemIndexForTests()
})

it('a connection switch clears the origin and format facets and shows only the new machine’s items', async () => {
  render(
    <MemoryRouter initialEntries={['/?origin=uploaded&format=spreadsheet']}>
      <LibraryPage />
    </MemoryRouter>
  )

  // The upload is filtered in; the tool-read PDF is never indexed, the generated PDF is filtered out.
  expect(await screen.findByRole('button', { name: 'budget.xlsx' })).toBeTruthy()
  expect(screen.queryByRole('button', { name: 'summary.pdf' })).toBeNull()
  expect(screen.queryByRole('button', { name: 'unrelated.pdf' })).toBeNull()
  expect(screen.getByRole('combobox', { name: 'Origin' }).textContent).toBe('Uploaded by you')

  act(() => $connection.set({ connectionId: 'homelab', profile: 'ops' } as unknown as HermesConnection))

  await waitFor(() => expect(screen.getByRole('combobox', { name: 'Origin' }).textContent).toBe('Made by the agent'))
  expect(screen.getByRole('combobox', { name: 'Format' }).textContent).toBe('Any format')
  expect(await screen.findByRole('button', { name: 'ops-report.pdf' })).toBeTruthy()
  expect(screen.queryByRole('button', { name: 'budget.xlsx' })).toBeNull()
  expect(screen.queryByRole('button', { name: 'summary.pdf' })).toBeNull()
})

it('a profile switch on the same machine clears the facets too', async () => {
  render(
    <MemoryRouter initialEntries={['/?origin=uploaded&format=spreadsheet']}>
      <LibraryPage />
    </MemoryRouter>
  )

  expect(await screen.findByRole('button', { name: 'budget.xlsx' })).toBeTruthy()

  act(() => $activeGatewayProfile.set('ops'))

  await waitFor(() => expect(screen.getByRole('combobox', { name: 'Origin' }).textContent).toBe('Made by the agent'))
  expect(screen.getByRole('combobox', { name: 'Format' }).textContent).toBe('Any format')
  expect(await screen.findByRole('button', { name: 'summary.pdf' })).toBeTruthy()
  expect(screen.queryByRole('button', { name: 'budget.xlsx' })).toBeNull()
})
