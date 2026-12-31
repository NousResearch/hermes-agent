import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { _resetItemIndexForTests } from '@/store/item-index'
import { $shellChoice } from '@/store/shell-variant'

import { LibraryPage } from './library-page'

const listAllProfileSessions = vi.hoisted(() => vi.fn())
const getSessionMessages = vi.hoisted(() => vi.fn())

vi.mock('@/hermes', async () => ({
  ...(await vi.importActual('@/hermes')),
  listAllProfileSessions,
  getSessionMessages
}))

const IMAGES = 20
const SRC = 'data:image/png;base64,AA=='

/** jsdom lays nothing out, so the test says which thumbnails came near, and against which scroller. */
const watched = new Map<Element, { near: () => void; root: Element | null }>()

class ScrollObserver {
  constructor(
    private readonly onChange: IntersectionObserverCallback,
    private readonly options: IntersectionObserverInit
  ) {}
  observe(node: Element) {
    const entry = { isIntersecting: true, target: node } as unknown as IntersectionObserverEntry
    const near = () => this.onChange([entry], this as unknown as IntersectionObserver)
    watched.set(node, { near, root: (this.options.root as Element | null) ?? null })
  }
  unobserve() {}
  disconnect() {}
}

/** The image reads under test; the item index also syncs each chat's kept list over this hook. */
const readPaths = () =>
  vi
    .mocked(window.hermesDesktop.api)
    .mock.calls
    .map(([request]) => request.path)
    .filter(path => path.startsWith('/api/fs/'))
    .map(path => new URLSearchParams(path.split('?')[1]).get('path'))

beforeEach(() => {
  $shellChoice.set(true)
  listAllProfileSessions.mockResolvedValue({
    sessions: [
      { id: 'art', title: 'Moodboard', profile: 'design', connection_id: 'studio', last_active: 10, message_count: 1 }
    ]
  })
  getSessionMessages.mockResolvedValue({
    session_id: 'art',
    messages: Array.from({ length: IMAGES }, (_, index) => ({
      role: 'assistant',
      timestamp: 1000 + index,
      content: `MEDIA:/out/shot-${index}.png`
    }))
  })
  vi.stubGlobal('hermesDesktop', { api: vi.fn().mockResolvedValue(SRC) })
  vi.stubGlobal('IntersectionObserver', ScrollObserver)
})

afterEach(() => {
  cleanup()
  watched.clear()
  $shellChoice.set(null)
  vi.clearAllMocks()
  vi.unstubAllGlobals()
  window.localStorage.clear()
  _resetItemIndexForTests()
})

const mount = () =>
  render(
    <MemoryRouter initialEntries={['/?tab=image']}>
      <LibraryPage />
    </MemoryRouter>
  )

const card = (index: number) => screen.findByRole('button', { name: new RegExp(`^shot-${index}\\.png`) })
const thumbOf = (button: HTMLElement) => button.querySelector('[data-slot="library-thumb"]')!

it('reads an image only when its card comes near the visible part of the list', async () => {
  const { container } = mount()
  const newest = thumbOf(await card(IMAGES - 1))
  await act(async () => {})

  expect(readPaths()).toEqual([])
  expect(watched.get(newest)?.root).toBe(container.querySelector('.library-stage'))

  await act(async () => watched.get(newest)!.near())

  expect(readPaths()).toEqual([`/out/shot-${IMAGES - 1}.png`])
  await waitFor(() => expect(newest.querySelector('img')?.getAttribute('src')).toBe(SRC))
})

it('keeps a thumbnail it read when a preview closes, and reads it again after Refresh', async () => {
  mount()
  const name = IMAGES - 1
  await act(async () => watched.get(thumbOf(await card(name)))!.near())
  expect(readPaths()).toHaveLength(1)

  fireEvent.click(await card(name - 1))
  fireEvent.keyDown(screen.getByRole('heading', { name: `shot-${name - 1}.png` }), { key: 'Escape' })
  vi.mocked(window.hermesDesktop.api).mockClear()
  const again = thumbOf(await card(name))
  await act(async () => watched.get(again)!.near())

  await waitFor(() => expect(again.querySelector('img')?.getAttribute('src')).toBe(SRC))
  expect(readPaths()).toEqual([])

  await act(async () => fireEvent.click(screen.getByRole('button', { name: 'Refresh' })))
  fireEvent.click(await card(name - 1))
  fireEvent.keyDown(screen.getByRole('heading', { name: `shot-${name - 1}.png` }), { key: 'Escape' })
  vi.mocked(window.hermesDesktop.api).mockClear()
  await act(async () => watched.get(thumbOf(await card(name)))!.near())

  expect(readPaths()).toEqual([`/out/shot-${name}.png`])
})
