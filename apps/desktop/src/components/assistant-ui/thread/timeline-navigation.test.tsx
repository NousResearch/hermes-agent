import { AssistantRuntimeProvider, type ThreadMessage, useExternalStoreRuntime } from '@assistant-ui/react'
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { atom } from 'nanostores'
import { Link, MemoryRouter, Route } from 'react-router'
import { afterEach, expect, it, vi } from 'vitest'

import { PRIMARY_SESSION_VIEW, SessionViewProvider } from '@/app/chat/session-view'
import { KeptChatRoutes } from '@/app/contrib/route-cover'
import { en } from '@/i18n/en'
import type { ChatMessage } from '@/lib/chat-messages'

import { ThreadTimeline } from './timeline'

const { hermesApi } = vi.hoisted(() => ({ hermesApi: vi.fn() }))
vi.mock(import('@/api/client'), async importOriginal => ({
  ...(await importOriginal()),
  hermesApi
}))

afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
  vi.useRealTimers()
})

const view = {
  ...PRIMARY_SESSION_VIEW,
  $storedId: atom<string | null>('timeline-navigation'),
  $runtimeId: atom<string | null>('timeline-navigation-runtime'),
  $messages: atom<ChatMessage[]>([
    { id: 'latest', role: 'user', rowId: 2500, timestamp: 0, parts: [{ type: 'text', text: 'Latest prompt' }] }
  ])
}

it('only pages a partial timeline on demand when returning to a kept chat', async () => {
  vi.useFakeTimers()
  vi.spyOn(HTMLElement.prototype, 'offsetHeight', 'get').mockReturnValue(300)
  vi.spyOn(HTMLElement.prototype, 'offsetWidth', 'get').mockReturnValue(48)
  const requestedCursors: number[] = []
  let previewsRead = 0
  hermesApi.mockImplementation(async ({ path }: { path: string }) => {
    const after = Number(new URL(path, 'https://test.invalid').searchParams.get('after_row_id'))
    requestedCursors.push(after)

    const more = after < 2000

    return {
      entries: Array.from({ length: 500 }, (_, i) => {
        const row_id = after + i + 1

        return {
          row_id,
          get preview() {
            previewsRead++

            return `Prompt ${row_id}`
          }
        }
      }),
      pagination: { has_more: more, next_cursor: more ? after + 500 : null }
    }
  })

  function Chat() {
    const runtime = useExternalStoreRuntime<ThreadMessage>({ messages: [], onNew: async () => {} })

    return (
      <SessionViewProvider value={view}>
        <AssistantRuntimeProvider runtime={runtime}>
          <textarea aria-label="Composer" />
          <ThreadTimeline />
        </AssistantRuntimeProvider>
      </SessionViewProvider>
    )
  }

  render(
    <MemoryRouter initialEntries={['/timeline-navigation']}>
      <Link to="/timeline-navigation">Chat</Link>
      <Link to="/profiles">Profiles</Link>
      <Link to="/artifacts">Library</Link>
      <KeptChatRoutes
        chat={<Route element={<Chat />} path="/:sessionId" />}
        pages={[
          <Route element={<p>Profiles page</p>} key="profiles" path="/profiles" />,
          <Route element={<p>Library page</p>} key="artifacts" path="/artifacts" />
        ]}
      />
    </MemoryRouter>
  )

  const settle = () => act(() => vi.advanceTimersByTimeAsync(200))
  const rail = () => screen.queryByRole('navigation', { name: 'Conversation timeline' })
  await settle()
  expect(requestedCursors).toEqual([0])
  const composer = screen.getByLabelText('Composer')

  for (const otherPage of ['Profiles', 'Library', 'Profiles']) {
    fireEvent.click(screen.getByRole('link', { name: otherPage }))
    expect(rail()).toBeNull()
    fireEvent.click(screen.getByRole('link', { name: 'Chat' }))
    await settle()
    expect(screen.getByLabelText('Composer')).toBe(composer)
    expect(rail()).not.toBeNull()
  }

  expect({ previewsRead, requestedCursors }).toEqual({ previewsRead: 500, requestedCursors: [0] })
  fireEvent.click(screen.getByRole('button', { name: en.assistant.thread.showEarlier }))
  await settle()
  expect({ previewsRead, requestedCursors }).toEqual({ previewsRead: 1000, requestedCursors: [0, 500] })
})
