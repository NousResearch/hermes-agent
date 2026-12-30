import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { _resetItemIndexForTests } from '@/store/item-index'
import { $shellChoice } from '@/store/shell-variant'

import { parseDelimited } from './library-delimited'
import { LibraryPage } from './library-page'

const listAllProfileSessions = vi.hoisted(() => vi.fn())
const getSessionMessages = vi.hoisted(() => vi.fn())

vi.mock('@/hermes', async () => ({
  ...(await vi.importActual('@/hermes')),
  listAllProfileSessions,
  getSessionMessages
}))

const SRC = 'data:image/png;base64,AA=='

// Newest first in the list: the last of these is the top row.
const FILES: Record<string, Record<string, unknown>> = {
  '/out/report.docx': {},
  '/out/blob.json': { binary: true, text: '' },
  '/out/page.html': { mimeType: 'text/html', text: '<h1>Launch</h1><script>window.ran = 1</script>' },
  '/out/run.py': { text: 'print("hello")' },
  '/out/sales.csv': { text: 'Region,Note\nNorth,"up, 4%"\nSouth,flat' }
}

const requests = () => vi.mocked(window.hermesDesktop.api).mock.calls.map(([request]) => request)

beforeEach(() => {
  $shellChoice.set(true)
  listAllProfileSessions.mockResolvedValue({
    sessions: [
      { id: 'art', title: 'Moodboard', profile: 'design', connection_id: 'studio', last_active: 10, message_count: 1 }
    ]
  })
  getSessionMessages.mockResolvedValue({
    session_id: 'art',
    messages: [...Object.keys(FILES), '/out/a.png', '/out/b.png', '/out/c.png'].map((path, index) => ({
      role: 'assistant',
      timestamp: 1000 + index,
      content: `MEDIA:${path}`
    }))
  })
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
  vi.clearAllMocks()
  vi.unstubAllGlobals()
  window.localStorage.clear()
  _resetItemIndexForTests()
})

const mount = (tab = 'file') =>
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
  expect(window.hermesDesktop.openExternal).toHaveBeenCalledTimes(1)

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
  await open('run.py')
  expect(within(pane).getByRole('heading', { name: 'run.py' })).toBeTruthy()

  fireEvent.keyDown(screen.getByRole('button', { name: 'run.py' }), { key: 'Escape' })
  expect(screen.queryByRole('complementary')).toBeNull()
  first.unmount()

  mount('image')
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
  mount('image')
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
