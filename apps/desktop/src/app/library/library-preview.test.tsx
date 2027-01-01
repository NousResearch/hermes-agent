import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { $widthClass } from '@/app/redesign/breakpoints'
import { _resetLibraryItemsForTests } from '@/store/library-items'
import { $connection } from '@/store/session'
import { $shellChoice } from '@/store/shell-variant'

import { parseDelimited } from './library-delimited'
import { libraryRow } from './library-items.test-util'
import { LibraryPage } from './library-page'

const getLibraryItems = vi.hoisted(() => vi.fn())

vi.mock('@/api/library-items', () => ({ getLibraryItems }))

const SRC = 'data:image/png;base64,AA=='
const art = { profile: 'design', session_id: 'art', session_title: 'Moodboard' }

/** The gateway lists these files of one chat, the last one newest. */
const list = (...paths: string[]) =>
  getLibraryItems.mockResolvedValue({
    items: paths.map((path, index) => libraryRow(path, { ...art, timestamp: 1000 + index }))
  })

// Newest first in the list: the last of these is the top row.
const FILES: Record<string, Record<string, unknown>> = {
  '/out/report.docx': {},
  '/out/blob.txt': { binary: true, text: '' },
  '/out/page.html': { mimeType: 'text/html', text: '<h1>Launch</h1><script>window.ran = 1</script>' },
  '/out/run.txt': { text: 'print("hello")' },
  '/out/sales.csv': { text: 'Region,Note\nNorth,"up, 4%"\nSouth,flat' }
}

/** The file reads under test. */
const requests = () =>
  vi
    .mocked(window.hermesDesktop.api)
    .mock.calls.map(([request]) => request)
    .filter(request => request.path.startsWith('/api/fs/'))

beforeEach(() => {
  $shellChoice.set(true)
  // The window is connected to the machine whose chats these are.
  $connection.set({ connectionId: 'studio', mode: 'local' } as never)
  // A tab press scrolls its own button into view; jsdom has no scrollIntoView.
  Element.prototype.scrollIntoView ??= () => undefined
  list(...Object.keys(FILES), '/out/a.png', '/out/b.png', '/out/c.png')
  vi.stubGlobal('hermesDesktop', {
    api: vi.fn(async (request: { path: string }) => {
      const path = new URLSearchParams(request.path.split('?')[1]).get('path') ?? ''

      return request.path.startsWith('/api/fs/read-text') ? { path, ...FILES[path] } : SRC
    }),
    openExternal: vi.fn()
  })
})

afterEach(() => {
  cleanup()
  $shellChoice.set(null)
  $connection.set(null)
  $widthClass.set('wide')
  vi.clearAllMocks()
  vi.unstubAllGlobals()
  window.localStorage.clear()
  _resetLibraryItemsForTests()
})

const mount = (tab = 'document') =>
  render(
    <MemoryRouter initialEntries={[`/?tab=${tab}`]}>
      <LibraryPage />
    </MemoryRouter>
  )

const open = async (name: string) => fireEvent.click(await screen.findByRole('button', { name }))

it('shows a CSV as a table, read from the machine and profile that own its chat, and as its source', async () => {
  mount()
  await open('sales.csv')

  const table = await screen.findByRole('table')
  expect([...table.querySelectorAll('tr')].map(row => [...row.children].map(cell => cell.textContent))).toEqual([
    ['Region', 'Note'],
    ['North', 'up, 4%'],
    ['South', 'flat']
  ])
  expect(requests()).toEqual([
    expect.objectContaining({
      connectionId: 'studio',
      path: '/api/fs/read-text?path=%2Fout%2Fsales.csv&session_id=art',
      profile: 'design'
    })
  ])

  fireEvent.click(screen.getByRole('button', { name: 'Source' }))
  expect(await screen.findByText(/North,"up, 4%"/)).toBeTruthy()
})

it('steps through the files it can show and leaves the others to their apps', async () => {
  mount()
  await open('report.docx')
  expect(screen.queryByRole('heading', { name: 'report.docx' })).toBeNull()
  await waitFor(() => expect(window.hermesDesktop.openExternal).toHaveBeenCalledTimes(1))

  await open('sales.csv')
  expect(screen.getByText('CSV · 1 of 4')).toBeTruthy()
  fireEvent.keyDown(screen.getByRole('heading', { name: 'sales.csv' }), { key: 'ArrowRight' })
  expect(await screen.findByText(/print\("hello"\)/)).toBeTruthy()

  fireEvent.click(screen.getByRole('button', { name: 'Next file' }))
  const frame = await screen.findByTitle<HTMLIFrameElement>('page.html')
  expect(frame.getAttribute('sandbox')).toBe('allow-scripts')
  expect(frame.getAttribute('srcdoc')).toContain("default-src 'none'")

  fireEvent.click(screen.getByRole('button', { name: 'Next file' }))
  expect((await screen.findByRole('alert')).textContent).toContain('This file has no preview here.')
  expect(screen.getByRole<HTMLButtonElement>('button', { name: 'Next file' }).disabled).toBe(true)
})

it('keeps the list beside the preview, swaps items from it, and remembers the choice', async () => {
  const first = mount()
  await open('sales.csv')
  fireEvent.click(screen.getByRole('button', { name: 'Show beside the list' }))

  const pane = screen.getByRole('complementary', { name: 'Preview' })
  expect(within(pane).getByRole('heading', { name: 'sales.csv' })).toBeTruthy()
  await open('run.txt')
  expect(within(pane).getByRole('heading', { name: 'run.txt' })).toBeTruthy()

  fireEvent.keyDown(screen.getByRole('button', { name: 'run.txt' }), { key: 'Escape' })
  expect(screen.queryByRole('complementary')).toBeNull()
  first.unmount()

  mount('media')
  await act(async () => fireEvent.click(await screen.findByRole('button', { name: /^c\.png/ })))
  expect(screen.getByRole('complementary', { name: 'Preview' })).toBeTruthy()

  // The full-window image closes on its own Escape; the pane under it stays.
  fireEvent.click(screen.getByRole('button', { name: 'Open full size' }))
  fireEvent.keyDown(await screen.findByRole('dialog', { name: 'c.png' }), { key: 'Escape' })
  await waitFor(() => expect(screen.queryByRole('dialog')).toBeNull())
  expect(screen.getByRole('complementary', { name: 'Preview' })).toBeTruthy()

  fireEvent.click(screen.getByRole('button', { name: 'Show on the full page' }))
  expect(screen.queryByRole('complementary')).toBeNull()
  expect(screen.getByRole('heading', { name: 'c.png' })).toBeTruthy()
})

it('compares two images, stepping and swapping the second one, and Escape leaves only the comparison', async () => {
  mount('media')
  fireEvent.click(await screen.findByRole('button', { name: /^c\.png/ }))
  fireEvent.click(screen.getByRole('button', { name: 'Compare' }))
  const title = screen.getByRole('heading', { level: 1 })

  expect(screen.getByText('c.png compared with b.png')).toBeTruthy()
  expect(await screen.findAllByRole('img', { name: /\.png$/ })).toHaveLength(2)

  // Only the second image moves, and never onto the first.
  fireEvent.keyDown(title, { key: 'ArrowRight' })
  expect(screen.getByText('c.png compared with a.png')).toBeTruthy()
  fireEvent.keyDown(title, { key: 'ArrowLeft' })
  fireEvent.keyDown(title, { key: 'ArrowLeft' })
  expect(screen.getByText('c.png compared with b.png')).toBeTruthy()

  fireEvent.click(screen.getByRole('button', { name: 'Zoom in' }))
  await waitFor(() =>
    expect(screen.getAllByRole('img', { name: /\.png$/ }).map(image => image.style.width)).toEqual(['150%', '150%'])
  )

  fireEvent.click(screen.getByRole('button', { name: 'Swap images' }))
  expect(screen.getByText('b.png compared with c.png')).toBeTruthy()

  fireEvent.keyDown(title, { key: 'Escape' })
  expect(screen.queryByText(/compared with/)).toBeNull()
  expect(screen.getByRole('heading', { name: 'b.png' })).toBeTruthy()
})

it('keeps one live preview when it moves beside the list and when the window narrows', async () => {
  mount()
  await open('page.html')
  const frame = await screen.findByTitle<HTMLIFrameElement>('page.html')

  // A frame taken out of the document, even for a moment, loads its page again.
  const removed: Node[] = []
  const observer = new MutationObserver(changes => removed.push(...changes.flatMap(change => [...change.removedNodes])))
  observer.observe(window.document.body, { childList: true, subtree: true })

  fireEvent.click(screen.getByRole('button', { name: 'Show beside the list' }))
  expect(within(screen.getByRole('complementary', { name: 'Preview' })).getByTitle('page.html')).toBe(frame)
  act(() => $widthClass.set('compact'))
  expect(screen.queryByRole('complementary')).toBeNull()
  expect(screen.getByTitle('page.html')).toBe(frame)
  act(() => $widthClass.set('wide'))
  expect(within(screen.getByRole('complementary', { name: 'Preview' })).getByTitle('page.html')).toBe(frame)

  removed.push(...observer.takeRecords().flatMap(change => [...change.removedNodes]))
  observer.disconnect()
  expect(removed.some(node => node.contains(frame))).toBe(false)
  expect(requests()).toHaveLength(1)
})

it('reads what a remote agent made on this computer from this computer', async () => {
  $connection.set({ connectionId: 'studio', mode: 'remote' } as never)
  getLibraryItems.mockResolvedValue({
    items: [
      libraryRow('/out/sales.csv', { ...art, on_user_device: true }),
      libraryRow('/out/tour.mp4', { ...art, on_user_device: true }),
      libraryRow('/out/run.txt', art)
    ]
  })
  Object.assign(window.hermesDesktop, {
    normalizePreviewTarget: vi.fn(async (path: string) => ({ kind: 'file', path, previewKind: 'text' })),
    readFileText: vi.fn(async (path: string) => ({ path, text: 'Region\nHere' }))
  })
  const { container } = mount()

  await open('sales.csv')
  expect(await screen.findByRole('cell', { name: 'Here' })).toBeTruthy()
  fireEvent.keyDown(screen.getByRole('heading', { name: 'sales.csv' }), { key: 'Escape' })
  fireEvent.click(screen.getByRole('tab', { name: /^Images and videos/ }))
  fireEvent.click(await screen.findByRole('button', { name: /tour\.mp4/ }))
  await waitFor(() =>
    expect(container.querySelector('.library-preview video')?.getAttribute('src')).toBe(
      'hermes-media://stream/%2Fout%2Ftour.mp4'
    )
  )
  expect(requests()).toEqual([])
  // Its other files are still its own.
  fireEvent.keyDown(screen.getByRole('heading', { name: 'tour.mp4' }), { key: 'Escape' })
  fireEvent.click(screen.getByRole('tab', { name: /^Documents/ }))
  await open('run.txt')
  expect(await screen.findByText(/print\("hello"\)/)).toBeTruthy()
  expect(requests()).toEqual([expect.objectContaining({ connectionId: 'studio', profile: 'design' })])
})

it('plays a clip from the sandbox of a chat no list here has', async () => {
  list('/workspace/tour.mp4')
  const { container } = mount('media')
  fireEvent.click(await screen.findByRole('button', { name: /tour\.mp4/ }))
  await waitFor(() =>
    expect(container.querySelector('.library-preview video')?.getAttribute('src')).toBe(
      'hermes-media://remote/%2Fworkspace%2Ftour.mp4?connectionId=studio&profile=design&sessionId=art'
    )
  )
})

it('reads quoted fields, line breaks inside them, and says when rows are left out', () => {
  expect(parseDelimited('\uFEFFa,b\r\n"x ""y""","1\n2"\r\n\r\nlast,', ',', 10)).toEqual({
    more: false,
    rows: [
      ['a', 'b'],
      ['x "y"', '1\n2'],
      ['last', '']
    ]
  })
  expect(parseDelimited('a\tb\n1\t2\n3\t4\n', '\t', 2)).toEqual({
    more: true,
    rows: [
      ['a', 'b'],
      ['1', '2']
    ]
  })
})

it('steps past a file whose name and text both match once, not twice', async () => {
  // sales.csv is listed because its name matches and found again by its text: one file, one step.
  vi.mocked(window.hermesDesktop.api).mockImplementation(async (request: { path: string }) => {
    const path = new URLSearchParams(request.path.split('?')[1]).get('path') ?? ''

    return request.path.startsWith('/api/fs/read-text')
      ? { path, ...FILES[path], ...(path === '/out/sales.csv' ? { text: 'sales are up, 4%' } : {}) }
      : SRC
  })

  mount()
  fireEvent.change(screen.getByLabelText('Search documents'), { target: { value: 'sales' } })
  fireEvent.click(await screen.findByRole('button', { name: /Search inside \d+ text files/ }))
  fireEvent.click(await screen.findByRole('button', { name: /sales are up/ }))

  expect(await screen.findByText('CSV · 1 of 1')).toBeTruthy()
  expect(screen.getByRole('button', { name: 'Next file' })).toHaveProperty('disabled', true)
})
