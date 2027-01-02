import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { _resetLibraryItemsForTests, noteLibraryChanged } from '@/store/library-items'
import { $shellChoice } from '@/store/shell-variant'

import { libraryRow } from './library-items.test-util'
import { LibraryPage } from './library-page'

const getLibraryItems = vi.hoisted(() => vi.fn())

vi.mock('@/api/library-items', () => ({ getLibraryItems }))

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

/** The image reads under test. */
const readPaths = () =>
  vi
    .mocked(window.hermesDesktop.api)
    .mock.calls
    .map(([request]) => request.path)
    .filter(path => path.startsWith('/api/fs/'))
    .map(path => new URLSearchParams(path.split('?')[1]).get('path'))

beforeEach(() => {
  $shellChoice.set(true)
  getLibraryItems.mockResolvedValue({
    items: Array.from({ length: IMAGES }, (_, index) =>
      libraryRow(`/out/shot-${index}.png`, { session_id: 'art', timestamp: 1000 + index })
    )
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
  _resetLibraryItemsForTests()
})

const mount = () =>
  render(
    <MemoryRouter initialEntries={['/?tab=media']}>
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

  // The same chat writes that file again. Once its new version is shown, its card reads the file again.
  const listed = (await getLibraryItems()) as { items: ReturnType<typeof libraryRow>[] }

  getLibraryItems.mockResolvedValue({
    items: listed.items.map(row => (row.value.endsWith(`shot-${IMAGES - 1}.png`) ? { ...row, timestamp: 5000 } : row))
  })
  vi.mocked(window.hermesDesktop.api).mockClear()
  act(() => noteLibraryChanged())
  fireEvent.click(await screen.findByRole('button', { name: '1 new' }))

  await waitFor(() => expect(readPaths()).toEqual([`/out/shot-${IMAGES - 1}.png`]))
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
