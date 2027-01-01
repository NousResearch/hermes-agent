import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { freshDraftScope, takeSessionDraft } from '@/store/composer'
import { _resetLibraryItemsForTests } from '@/store/library-items'
import { $freshSessionRequest, $newChatRoute, markFreshSessionServed } from '@/store/profile'
import { $connection } from '@/store/session'
import { $shellChoice } from '@/store/shell-variant'

import { libraryRow } from './library-items.test-util'
import { LibraryPage } from './library-page'

/** The bridge to the gateway is the only stand-in: it answers the Library's list and the chat's transcript. */
const paths: { connectionId?: string; method?: string; path: string; profile?: string }[] = []

/** What the gateway lists for the chat below: each file with the transcript row that made it. */
const ROWS = [
  ['/out/unrelated.png', 2],
  ['/out/harbor.png', 4],
  ['/out/brief.md', 6],
  ['/out/later.png', 8]
].map(([value, row]) =>
  libraryRow(String(value), {
    message_id: Number(row),
    profile: 'design',
    session_id: 'art',
    session_title: 'Moodboard',
    timestamp: 1000 + Number(row)
  })
)

const MESSAGES = [
  { content: 'An unrelated question', id: 1, role: 'user' },
  { content: 'MEDIA:/out/unrelated.png', id: 2, role: 'assistant' },
  { content: 'Draw a harbor poster and write the brief', id: 3, role: 'user' },
  { content: '{"output_path": "/out/harbor.png"}', id: 4, role: 'tool', tool_name: 'image_generate' },
  { content: '[background job 7 finished]', display_kind: 'process_complete', id: 5, role: 'user' },
  {
    content: 'Here is the poster.\nMEDIA:/out/harbor.png\nMEDIA:/out/brief.md\nSee https://example.com/harbor',
    id: 6,
    role: 'assistant'
  },
  { content: 'Thanks. Now a different one', id: 7, role: 'user' },
  { content: 'MEDIA:/out/later.png', id: 8, role: 'assistant' }
].map((message, index) => ({ ...message, timestamp: 1000 + index }))

beforeEach(() => {
  $shellChoice.set(true)
  // The window is connected to the machine whose chat this is.
  $connection.set({ connectionId: 'studio', mode: 'local' } as never)
  paths.length = 0
  vi.stubGlobal('hermesDesktop', {
    api: vi.fn(async (request: (typeof paths)[number]) => {
      paths.push(request)

      if (request.path.includes('/messages')) {
        const offset = Number(new URL(request.path, 'http://x').searchParams.get('offset') ?? 0)

        // Three rows a page: the request and what it made are never on one page.
        return {
          messages: MESSAGES.slice(offset, offset + 3),
          pagination: { limit: 3, offset, order: 'oldest', returned: 3 },
          session_id: 'art'
        }
      }

      return request.path.includes('/library-items') ? { items: ROWS } : {}
    })
  })
})

afterEach(() => {
  cleanup()
  $shellChoice.set(null)
  $newChatRoute.set(null)
  $connection.set(null)
  vi.unstubAllGlobals()
  window.localStorage.clear()
  _resetLibraryItemsForTests()
})

async function openDetails(tab: string, name: string) {
  render(
    <MemoryRouter initialEntries={[`/?tab=${tab}`]}>
      <LibraryPage />
    </MemoryRouter>
  )
  fireEvent.click(await screen.findByRole('button', { name: `Details of ${name}` }))

  return screen.findByRole('dialog')
}

it('shows an item’s own request and reply, and only what that request made', async () => {
  const dialog = await openDetails('document', 'brief.md')

  expect(await within(dialog).findByText('Draw a harbor poster and write the brief')).toBeTruthy()
  expect(within(dialog).getByRole('region', { name: 'Reply' }).textContent).toContain('Here is the poster.')
  expect(within(dialog).getByRole('region', { name: 'Reply' }).textContent).not.toMatch(/media/i)

  const together = within(dialog).getByRole('list')
  expect(
    within(together)
      .getAllByRole('listitem')
      .map(entry => entry.textContent)
  ).toEqual([expect.stringContaining('harbor.png')])

  // Read from the machine and profile that own the chat.
  const reads = paths.filter(request => request.path.includes('/messages'))
  expect(reads.length).toBeGreaterThan(0)
  expect(reads.every(read => read.connectionId === 'studio' && read.profile === 'design')).toBe(true)
})

it('keeps a local chat’s transcript read on this computer', async () => {
  $connection.set(null)
  const dialog = await openDetails('document', 'brief.md')

  expect(await within(dialog).findByText('Draw a harbor poster and write the brief')).toBeTruthy()
  // A read without the owning connection follows whichever backend is active; this chat belongs to
  // the local one.
  const reads = paths.filter(request => request.path.includes('/messages'))
  expect(reads.length).toBeGreaterThan(0)
  expect(reads.every(read => read.connectionId === 'local' && read.profile === 'design')).toBe(true)
})

it('reuses the request as an unsent draft for the agent that made the item', async () => {
  const dialog = await openDetails('document', 'brief.md')
  const before = $freshSessionRequest.get()

  fireEvent.click(await within(dialog).findByRole('button', { name: 'Use request in new chat' }))
  expect($freshSessionRequest.get()).toBe(before + 1)
  expect($newChatRoute.get()).toMatchObject({ connectionId: 'studio', profile: 'design' })

  markFreshSessionServed($freshSessionRequest.get())
  await waitFor(() =>
    expect(takeSessionDraft(freshDraftScope())).toEqual({
      attachments: [],
      text: 'Draw a harbor poster and write the brief'
    })
  )
  expect(paths.filter(request => request.method && request.method !== 'GET')).toEqual([])
})

it('opens an image made together from a searched list', async () => {
  render(
    <MemoryRouter initialEntries={['/?tab=document']}>
      <LibraryPage />
    </MemoryRouter>
  )
  await screen.findByRole('button', { name: 'Details of brief.md' })
  fireEvent.change(screen.getByRole('textbox'), { target: { value: 'brief.md' } })
  await waitFor(() => expect(screen.queryByText('unrelated.png')).toBeNull())
  fireEvent.click(screen.getByRole('button', { name: 'Details of brief.md' }))
  fireEvent.click(await within(await screen.findByRole('dialog')).findByRole('button', { name: /harbor\.png/ }))

  // The image's preview is on the stage, in place of the list and its search.
  expect(await screen.findByRole('button', { name: 'Open full size' })).toBeTruthy()
  expect(screen.queryByRole('textbox')).toBeNull()
})
