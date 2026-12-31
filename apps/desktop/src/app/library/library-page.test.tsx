import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { _resetItemHistoryForTests } from '@/store/item-history'
import { _resetItemIndexForTests, persistOwner } from '@/store/item-index'
import { $removedSessionIds } from '@/store/session-removal'
import { $shellChoice } from '@/store/shell-variant'

import { LibraryPage } from './library-page'

const listAllProfileSessions = vi.hoisted(() => vi.fn())
const getSessionMessages = vi.hoisted(() => vi.fn())
const openSessionFromPicker = vi.hoisted(() => vi.fn())
const setSessionOwnerHint = vi.hoisted(() => vi.fn())

vi.mock('@/hermes', async () => ({
  ...(await vi.importActual('@/hermes')),
  listAllProfileSessions,
  getSessionMessages
}))
vi.mock('../open-session', () => ({ openSessionFromPicker }))
vi.mock('@/store/session', async () => ({ ...(await vi.importActual('@/store/session')), setSessionOwnerHint }))

const IMAGES = 30

/** jsdom delivers no intersections: every thumbnail here is in view as soon as it is watched. */
class InViewObserver {
  constructor(private readonly onChange: IntersectionObserverCallback) {}
  observe(target: Element) {
    const entry = { isIntersecting: true, target } as unknown as IntersectionObserverEntry
    this.onChange([entry], this as unknown as IntersectionObserver)
  }
  unobserve() {}
  disconnect() {}
}

beforeEach(() => {
  $shellChoice.set(true)
  vi.stubGlobal('IntersectionObserver', InViewObserver)
  listAllProfileSessions.mockResolvedValue({
    sessions: [
      { id: 'art', title: 'Moodboard', profile: 'design', connection_id: 'studio', last_active: 10, message_count: 4 }
    ]
  })
  getSessionMessages.mockResolvedValue({
    session_id: 'art',
    messages: [
      ...Array.from({ length: IMAGES }, (_, index) => ({
        role: 'assistant',
        timestamp: 1000 + index,
        content: `MEDIA:/out/shot-${String(index).padStart(2, '0')}.png`
      })),
      { role: 'assistant', timestamp: 2000, content: 'MEDIA:/out/brief.md and https://example.com/guide' }
    ]
  })
  vi.stubGlobal('hermesDesktop', {
    readFileText: vi.fn().mockResolvedValue({ path: '/out/brief.md', text: '# Brief\n\nLaunch checklist ready.' }),
    saveGatewayFile: vi.fn().mockResolvedValue({ saved: true }),
    api: vi
      .fn()
      .mockImplementation((req: { path?: string }) =>
        req?.path?.includes('/api/fs/read-text')
          ? Promise.resolve({ path: '/out/brief.md', text: '# Brief\n\nLaunch checklist ready.' })
          : Promise.resolve('data:image/png;base64,AA==')
      )
  })
})

afterEach(() => {
  cleanup()
  $shellChoice.set(null)
  vi.clearAllMocks()
  vi.unstubAllGlobals()
  window.localStorage.clear()
  _resetItemIndexForTests()
  _resetItemHistoryForTests()
  $removedSessionIds.set(new Set())
})

const mount = (path = '/') =>
  render(
    <MemoryRouter initialEntries={[path]}>
      <LibraryPage />
    </MemoryRouter>
  )

it.each(['file://nas/share/', String.raw`\\nas\share` + '\\'])(
  'reads only the selected share image in preview and full size: %s',
  async root => {
    listAllProfileSessions.mockResolvedValue({
      sessions: [{ id: 'art', profile: 'design', connection_id: 'local', last_active: 10, message_count: 2 }]
    })
    getSessionMessages.mockResolvedValue({
      session_id: 'art',
      messages: ['chart.png', 'neighbor.png'].map((name, timestamp) => ({
        role: 'assistant',
        timestamp: 1000 + timestamp,
        content: `MEDIA:${root}${name}`
      }))
    })
    const src = 'data:image/png;base64,AA=='
    const readFileDataUrl = vi.fn(async () => src)
    vi.stubGlobal('hermesDesktop', { readFileDataUrl })
    mount('/?tab=image')
    const chart = await screen.findByRole('button', { name: /chart\.png/ })
    expect(screen.getByRole('button', { name: /neighbor\.png/ })).toBeTruthy()
    expect(readFileDataUrl).not.toHaveBeenCalled()
    fireEvent.click(chart)
    await waitFor(() => expect(readFileDataUrl).toHaveBeenCalledTimes(1), { timeout: 1000 })
    fireEvent.click(await screen.findByRole('button', { name: 'Open full size' }))
    const dialog = await screen.findByRole('dialog', { name: 'chart.png' })
    expect((await within(dialog).findByAltText('chart.png')).getAttribute('src')).toBe(src)
    expect(readFileDataUrl.mock.calls).toEqual([
      [String.raw`\\nas\share\chart.png`, undefined],
      [String.raw`\\nas\share\chart.png`, undefined]
    ])
  }
)

it("shows a Docker agent's image from a chat on this computer that was never opened", async () => {
  listAllProfileSessions.mockResolvedValue({
    sessions: [{ id: 'art', profile: 'design', connection_id: 'local', last_active: 10, message_count: 1 }]
  })
  getSessionMessages.mockResolvedValue({
    session_id: 'art',
    messages: [{ role: 'assistant', timestamp: 1000, content: 'MEDIA:/workspace/chart.png' }]
  })
  const src = 'data:image/png;base64,AA=='
  const api = vi.fn(async (_request: { path: string; profile?: string }) => ({ mtimeMs: 1, path: '/host/chart.png' }))
  vi.stubGlobal('hermesDesktop', {
    api,
    getConnection: async () => ({ mode: 'local' }),
    getConnectionFor: async () => ({ mode: 'local' }),
    readFileDataUrl: async (path: string) => (path === '/host/chart.png' ? src : { error: 'ENOENT', ok: false })
  })
  const { container } = mount('/?tab=image')

  await waitFor(() => expect(container.querySelector('[data-slot="library-thumb"] img')?.getAttribute('src')).toBe(src))
  expect(api.mock.calls.map(([request]) => request).find(request => request.path.startsWith('/api/fs/'))).toMatchObject(
    {
      path: '/api/fs/stat?path=%2Fworkspace%2Fchart.png&session_id=art',
      profile: 'design'
    }
  )
})

it('counts each kind in the horizontal tab bar and pages the images 24 at a time', async () => {
  mount('/?tab=image')

  const tabs = await screen.findByRole('tablist', { name: 'Library' })
  await waitFor(() => expect(within(tabs).getByRole('tab', { name: /Images,\s*30/ })).toBeTruthy())
  expect(within(tabs).getByRole('tab', { name: /All,\s*32/ })).toBeTruthy()
  expect(screen.getByText('1–24 of 30 images')).toBeTruthy()

  fireEvent.click(screen.getByRole('button', { name: 'Page 2' }))
  expect(screen.getByText('25–30 of 30 images')).toBeTruthy()
  expect(screen.getAllByRole('button', { name: /^shot-\d+\.png/ })).toHaveLength(6)
})

it('opens an item’s chat on the machine and profile that own it', async () => {
  mount('/?tab=file')

  fireEvent.click(await screen.findByRole('button', { name: /Moodboard/ }))

  expect(setSessionOwnerHint).toHaveBeenCalledWith('art', { connectionId: 'studio', profile: 'design' })
  expect(openSessionFromPicker).toHaveBeenCalledWith('art', expect.any(Function))
})

it('steps through an image preview with the arrows, enlarges it, and Escape closes one layer at a time', async () => {
  mount('/?tab=image')

  fireEvent.click(await screen.findByRole('button', { name: /^shot-29\.png/ }))
  expect(screen.getByText('1 of 30')).toBeTruthy()

  fireEvent.keyDown(screen.getByText('1 of 30'), { key: 'ArrowRight' })
  expect(screen.getByRole('heading', { name: 'shot-28.png' })).toBeTruthy()

  const enlarge = await screen.findByRole('button', { name: 'Open full size' })
  enlarge.focus()
  fireEvent.click(enlarge)
  const dialog = await screen.findByRole('dialog', { name: 'shot-28.png' })

  fireEvent.click(within(dialog).getByRole('button', { name: 'Download' }))
  await waitFor(() =>
    expect(window.hermesDesktop.saveGatewayFile).toHaveBeenCalledWith(
      expect.objectContaining({ connectionId: 'studio', path: '/out/shot-28.png', profile: 'design', sessionId: 'art' })
    )
  )

  fireEvent.keyDown(dialog, { key: 'Escape' })
  await waitFor(() => expect(screen.queryByRole('dialog')).toBeNull())
  await waitFor(() => expect(document.activeElement).toBe(screen.getByRole('button', { name: 'Open full size' })))

  fireEvent.keyDown(screen.getByRole('button', { name: 'Open full size' }), { key: 'Escape' })
  expect(screen.queryByText(/of 30$/)).toBeNull()
  expect(screen.getByText('1–24 of 30 images')).toBeTruthy()
})

it('says when the library could not be checked, and Try again checks again', async () => {
  listAllProfileSessions.mockRejectedValueOnce(new Error('offline'))
  mount()

  const alert = await screen.findByRole('alert')
  expect(within(alert).getByText('The library could not load')).toBeTruthy()

  await act(async () => fireEvent.click(within(alert).getByRole('button', { name: 'Try again' })))

  await waitFor(() => expect(screen.queryByRole('alert')).toBeNull())
  expect(listAllProfileSessions).toHaveBeenCalledTimes(2)
  expect(await screen.findByRole('button', { name: 'brief.md' })).toBeTruthy()
})

it('heads All with a strip per kind, each counting what its View all opens', async () => {
  mount('/')

  const links = await screen.findByRole('button', { name: 'View all: Links' })
  expect(screen.getByRole('heading', { name: 'Files 1' })).toBeTruthy()
  expect(screen.getByRole('heading', { name: 'Links 1' })).toBeTruthy()

  fireEvent.click(links)

  await waitFor(() => expect(window.document.querySelector('a[href="https://example.com/guide"]')).toBeTruthy())
  expect(screen.queryByRole('button', { name: 'brief.md' })).toBeNull()
})

it('keeps the same matches from All through View all and across tabs', async () => {
  mount()
  const search = await screen.findByPlaceholderText('Search library')
  await screen.findByRole('button', { name: 'brief.md' })
  fireEvent.change(search, { target: { value: 'shot-2' } })
  await screen.findByRole('heading', { name: 'Images 10' })
  expect(screen.getByRole('tab', { name: /All,\s*10/ })).toBeTruthy()
  fireEvent.click(screen.getByRole('button', { name: 'View all: Images' }))
  await screen.findByText('1–10 of 10 images')
  expect(screen.getByRole('tab', { name: /Files,\s*0/ })).toBeTruthy()
  fireEvent.change(screen.getByPlaceholderText('Search images'), { target: { value: '' } })
  await screen.findByText('1–24 of 30 images')
})

it('can browse a single timeline, switch to a grid without losing search', async () => {
  mount()
  await screen.findByRole('button', { name: 'brief.md' })
  fireEvent.click(screen.getByRole('button', { name: 'List' }))
  const list = await screen.findByRole('table')
  expect(within(list).getAllByRole('row')).toHaveLength(33)
  expect(within(list).getAllByRole('button')[0]?.textContent).toBe('brief.md')
  fireEvent.change(screen.getByPlaceholderText('Search library'), { target: { value: 'shot-2' } })
  await screen.findByText('1–10 of 10 items')
  fireEvent.click(screen.getByRole('button', { name: 'Grid' }))
  expect(await screen.findAllByRole('button', { name: /^shot-2/ })).toHaveLength(10)
})

// The same file in two chats, and the same link on two machines whose chats share an id and agent.
it.each([
  { label: 'All chats', option: 'First draft', rows: ['brief.md First draft', 'guide First draft'] },
  { label: 'All agents', option: 'design', rows: ['brief.md First draft', 'guide Laptop copy'] },
  { label: 'All machines', option: 'studio', rows: ['brief.md Second draft', 'guide Second draft'] }
])('filters by source before listing repeated items once: $label', async ({ label, option, rows }) => {
  const chat = (id: string, title: string, profile: string, connection_id: string, last_active: number) => ({
    id,
    title,
    profile,
    connection_id,
    last_active,
    message_count: 1
  })
  listAllProfileSessions.mockResolvedValue({
    sessions: [
      chat('art', 'Laptop copy', 'design', 'local', 30),
      chat('next', 'Second draft', 'writer', 'studio', 20),
      chat('art', 'First draft', 'design', 'studio', 10)
    ]
  })
  getSessionMessages.mockImplementation(async (id: string, scope: { connectionId: string }) => {
    const local = scope.connectionId === 'local'
    const content = `${local ? '' : 'MEDIA:/out/brief.md and '}https://example.com/guide`
    return {
      session_id: id,
      messages: [{ role: 'assistant', timestamp: local ? 3000 : id === 'next' ? 2000 : 1000, content }]
    }
  })
  Element.prototype.scrollIntoView ??= () => undefined
  const listed = () =>
    screen
      .queryAllByRole('row')
      .slice(1)
      .map(row => {
        const text = row.textContent ?? ''
        const title = ['First draft', 'Second draft', 'Laptop copy'].find(name => text.includes(name))
        return `${text.includes('brief.md') ? 'brief.md' : 'guide'} ${title}`
      })
      .sort()
  mount()
  await screen.findByRole('button', { name: 'brief.md' })
  fireEvent.click(screen.getByRole('button', { name: 'List' }))
  await waitFor(() => expect(listed()).toEqual(['brief.md Second draft', 'guide Laptop copy']))

  fireEvent.click(screen.getByRole('button', { name: 'Filters' }))
  fireEvent.keyDown(screen.getByRole('combobox', { name: label }), { key: 'ArrowDown' })
  fireEvent.click(await screen.findByRole('option', { name: option }))
  await waitFor(() => expect(listed()).toEqual(rows))

  if (option === 'First draft') {
    fireEvent.click(screen.getAllByRole('button', { name: /First draft/ })[0]!)
    expect(setSessionOwnerHint).toHaveBeenCalledWith('art', { connectionId: 'studio', profile: 'design' })
  }
})

it('clears a source filter whose chat went away on refresh instead of hiding every item', async () => {
  const chat = (id: string, title: string, last_active: number) => ({
    id,
    title,
    profile: 'design',
    connection_id: 'local',
    last_active,
    message_count: 1
  })
  listAllProfileSessions.mockResolvedValue({ sessions: [chat('art', 'Keep', 20), chat('gone', 'Gone', 10)] })
  getSessionMessages.mockImplementation(async (id: string) => ({
    session_id: id,
    messages: [{ role: 'assistant', timestamp: id === 'art' ? 2000 : 1000, content: `MEDIA:/out/${id}.png` }]
  }))
  Element.prototype.scrollIntoView ??= () => undefined
  mount()
  fireEvent.click(await screen.findByRole('button', { name: 'List' }))
  fireEvent.click(screen.getByRole('button', { name: 'Filters' }))
  fireEvent.keyDown(screen.getByRole('combobox', { name: 'All chats' }), { key: 'ArrowDown' })
  fireEvent.click(await screen.findByRole('option', { name: 'Gone' }))
  await screen.findByRole('button', { name: 'gone.png' })

  listAllProfileSessions.mockResolvedValue({ sessions: [chat('art', 'Keep', 20)] })
  await act(async () => fireEvent.click(screen.getByRole('button', { name: 'Refresh' })))

  await waitFor(() => expect(screen.queryByRole('button', { name: 'Clear filters' })).toBeNull())
  expect(screen.getByRole('combobox', { name: 'All chats' }).textContent).toBe('All chats')
  expect(await screen.findByRole('button', { name: 'art.png' })).toBeTruthy()
})

it('closes a preview whose image went away, and opens the next image on the stage', async () => {
  mount('/?tab=image')

  fireEvent.click(await screen.findByRole('button', { name: /^shot-29\.png/ }))
  fireEvent.click(await screen.findByRole('button', { name: 'Open full size' }))
  await screen.findByRole('dialog', { name: 'shot-29.png' })

  act(() => $removedSessionIds.set(new Set(['art'])))
  await waitFor(() => expect(screen.queryByRole('dialog')).toBeNull())

  $removedSessionIds.set(new Set())
  await act(async () => fireEvent.click(screen.getByRole('button', { name: 'Refresh' })))
  // The image is back in the list; its preview and full-window view do not reopen by themselves.
  fireEvent.click(await screen.findByRole('button', { name: /^shot-28\.png/ }))

  expect(screen.getByRole('heading', { name: 'shot-28.png' })).toBeTruthy()
  expect(screen.queryByRole('dialog')).toBeNull()
})

it('keeps a filtered source’s own older mention of a repeated image previewable', async () => {
  listAllProfileSessions.mockResolvedValue({
    sessions: [
      { id: 'art', title: 'Newer', profile: 'design', connection_id: 'local', last_active: 20, message_count: 1 },
      { id: 'old', title: 'Older', profile: 'design', connection_id: 'local', last_active: 10, message_count: 1 }
    ]
  })
  getSessionMessages.mockImplementation(async (id: string) => ({
    session_id: id,
    messages: [{ role: 'assistant', timestamp: id === 'art' ? 2000 : 1000, content: 'MEDIA:/out/shared.png' }]
  }))
  Element.prototype.scrollIntoView ??= () => undefined
  mount('/?tab=image')
  await screen.findByRole('button', { name: /^shared\.png/ })

  // The index keeps only the newest mention of the shared image; this source lists its own older one.
  fireEvent.click(screen.getByRole('button', { name: 'Filters' }))
  fireEvent.keyDown(screen.getByRole('combobox', { name: 'All chats' }), { key: 'ArrowDown' })
  fireEvent.click(await screen.findByRole('option', { name: 'Older' }))
  fireEvent.click(await screen.findByRole('button', { name: /^shared\.png/ }))

  expect(await screen.findByRole('heading', { name: 'shared.png' })).toBeTruthy()
  expect(screen.getByRole('button', { name: 'Open full size' })).toBeTruthy()
})

it('previews markdown files inline in Library with Rendered/Source toggle and Escape back to the list (HADESK-96)', async () => {
  const { container } = mount('/?tab=file')
  const file = await screen.findByRole('button', { name: 'brief.md' })
  container.querySelector('.library-stage')!.scrollTop = 450
  fireEvent.click(file)

  const preview = await screen.findByRole('heading', { name: 'brief.md' })
  expect(preview).toBeTruthy()
  expect(await screen.findByText('Launch checklist ready.')).toBeTruthy()
  const stage = preview.closest('.library-stage')!
  expect(stage.scrollTop).toBe(0)

  fireEvent.click(screen.getByRole('button', { name: 'Source' }))
  expect(screen.getByText(/# Brief/)).toBeTruthy()

  fireEvent.keyDown(preview.closest('[data-slot="library-markdown-preview"]')!, { key: 'Escape' })
  await waitFor(() => expect(window.document.querySelector('[data-slot="library-markdown-preview"]')).toBeNull())
  // The list comes back where it was, and the file that opened the preview has the focus again.
  expect(container.querySelector('.library-stage')!.scrollTop).toBe(450)
  expect(window.document.activeElement).toBe(screen.getByRole('button', { name: 'brief.md' }))
})

it('gives the Links table one set of column tracks, its Added date inside the chat cell (HADESK-274)', async () => {
  mount('/?tab=link')

  const table = await screen.findByRole('table')
  const headers = [...table.querySelectorAll('thead th')]
  const row = table.querySelector('tbody tr')
  expect(row).toBeTruthy()

  // Header and body cells name the same tracks, so the columns cannot drift apart.
  const cells = [...row!.querySelectorAll('td')]
  expect(cells.map(td => td.className)).toEqual(headers.map(th => th.className))

  // "Added" is the second line of the chat cell, under the column's own header.
  expect(headers[3].textContent).toBe('Chat')
  expect(cells[3].querySelector('.library-chat-title')?.textContent).toBeTruthy()
  expect(cells[3].querySelector('.library-chat-date')?.textContent).toBeTruthy()
})

it('keeps the item details copy path control on the path row, not in the left padding (HADESK-274)', async () => {
  mount('/?tab=file')

  fireEvent.click(await screen.findByRole('button', { name: 'brief.md' }))

  const preview = await screen.findByRole('heading', { name: 'brief.md' })
  const meta = preview.closest<HTMLElement>('.library-preview')!.querySelector<HTMLElement>('.library-preview-meta')!
  const pathRow = meta.querySelector<HTMLElement>('.library-preview-path')!
  const actions = meta.querySelector<HTMLElement>('.library-preview-actions')!

  // The path and the copy control sit in the one meta row — the value's own row —
  // so the button stays beside the value it copies instead of wrapping away from it.
  expect(meta.contains(pathRow)).toBe(true)
  expect(meta.contains(actions)).toBe(true)
  expect(pathRow.contains(actions)).toBe(false)

  const copy = within(actions).getByRole('button', { name: 'Copy path' })
  expect(within(pathRow).getByText(/brief\.md/)).toBeTruthy()
  expect(meta.querySelectorAll('.library-preview-actions')).toHaveLength(1)
  expect(copy.closest('.library-preview-meta')).toBe(meta)
})

it('finds an item of an older chat once Search older chats has looked there', async () => {
  const chat = (id: string, last_active: number) => ({
    id,
    title: id,
    profile: 'design',
    last_active,
    message_count: 2
  })
  const recent = Array.from({ length: 30 }, (_, index) => chat(`recent${index}`, 1000 - index))
  listAllProfileSessions.mockImplementation(async (...args: unknown[]) => ({
    sessions: args[6] ? [chat('attic', 1)] : recent,
    total: 31
  }))
  getSessionMessages.mockImplementation(async (id: string) => ({
    session_id: id,
    messages: [{ role: 'assistant', timestamp: 1000, content: `MEDIA:/out/${id}.pdf` }]
  }))
  mount('/?tab=file')

  fireEvent.change(await screen.findByLabelText('Search files'), { target: { value: 'attic' } })
  expect(await screen.findByText('No matches')).toBeTruthy()
  expect(screen.getByText('Showing items from 30 chats')).toBeTruthy()

  fireEvent.click(screen.getByRole('button', { name: 'Search older chats' }))

  expect(await screen.findByRole('button', { name: 'attic.pdf' })).toBeTruthy()
  expect(await screen.findByText('Showing items from all 31 chats')).toBeTruthy()
  expect(screen.queryByRole('button', { name: 'Search older chats' })).toBeNull()
})

it('still offers older chats after a reload that paints a list checked moments ago', async () => {
  listAllProfileSessions.mockResolvedValue({
    sessions: Array.from({ length: 30 }, (_, index) => ({
      id: `recent${index}`,
      title: `recent${index}`,
      profile: 'design',
      last_active: 1000 - index,
      message_count: 2
    })),
    total: 31
  })
  mount()
  await screen.findByText('Showing items from 30 chats')

  persistOwner('local')
  cleanup()
  _resetItemIndexForTests()
  _resetItemHistoryForTests()
  listAllProfileSessions.mockClear()
  mount()

  expect(await screen.findByRole('button', { name: 'Search older chats' })).toBeTruthy()
  // The kept list has no total, so the reload asks for one however fresh the list is.
  await waitFor(() => expect(listAllProfileSessions).toHaveBeenCalled())
  expect(await screen.findByText('Showing items from 30 chats')).toBeTruthy()
})

it('searches inside only the files the source filters keep', async () => {
  const chat = (id: string, title: string, connection_id: string, last_active: number) => ({
    id,
    title,
    profile: 'design',
    connection_id,
    last_active,
    message_count: 1
  })
  listAllProfileSessions.mockResolvedValue({
    sessions: [chat('art', 'Here', 'local', 20), { ...chat('bx', 'Elsewhere', 'studio', 10), profile: 'other' }]
  })
  getSessionMessages.mockImplementation(async (id: string) => ({
    session_id: id,
    messages: [{ role: 'assistant', timestamp: 1000, content: `MEDIA:/out/${id}.md` }]
  }))
  const readFileText = vi.fn(async (path: string) => ({ path, text: 'Cobalt orchard' }))
  vi.stubGlobal('hermesDesktop', {
    api: vi.fn(async (request: { path: string }) =>
      request.path.includes('/api/fs/read-text')
        ? { path: '/out/bx.md', text: 'Cobalt orchard' }
        : 'data:image/png;base64,AA=='
    ),
    readFileText
  })
  Element.prototype.scrollIntoView ??= () => undefined

  mount('/?tab=file')
  await screen.findByRole('button', { name: 'art.md' })
  fireEvent.change(screen.getByPlaceholderText('Search files'), { target: { value: 'cobalt' } })

  // Both files hold the phrase, so both are offered...
  fireEvent.click(await screen.findByRole('button', { name: 'Search inside 2 text files' }))
  await screen.findByText('Searched 2 text files.')
  expect(window.document.querySelectorAll('.library-text-hit')).toHaveLength(2)

  // ...until a source filter leaves one of them out: the search for the old list ends with it.
  fireEvent.click(screen.getByRole('button', { name: 'Filters' }))
  fireEvent.keyDown(screen.getByRole('combobox', { name: 'All agents' }), { key: 'ArrowDown' })
  fireEvent.click(await screen.findByRole('option', { name: 'other' }))
  expect(await screen.findByRole('button', { name: 'Search inside 1 text file' })).toBeTruthy()
  expect(screen.queryByText('Inside files')).toBeNull()

  readFileText.mockClear()
  fireEvent.click(screen.getByRole('button', { name: 'Search inside 1 text file' }))
  await screen.findByText('Searched 1 text file.')
  expect(readFileText).not.toHaveBeenCalled()
  expect(window.document.querySelectorAll('.library-text-hit')).toHaveLength(1)
})
