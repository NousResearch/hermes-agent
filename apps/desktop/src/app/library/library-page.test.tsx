import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import {
  _resetLibraryItemsForTests,
  forgetLibraryItems,
  noteLibraryChanged,
  refreshLibraryItems
} from '@/store/library-items'
import { $connection } from '@/store/session'
import { $shellChoice } from '@/store/shell-variant'

import { libraryRow } from './library-items.test-util'
import { LibraryPage } from './library-page'

const getLibraryItems = vi.hoisted(() => vi.fn())
const getLibraryItemsFresh = vi.hoisted(() => vi.fn())
const openSessionFromPicker = vi.hoisted(() => vi.fn())
const setSessionOwnerHint = vi.hoisted(() => vi.fn())

vi.mock('@/api/library-items', () => ({ getLibraryItems, getLibraryItemsFresh }))
vi.mock('../open-session', () => ({ openSessionFromPicker }))
vi.mock('@/store/session', async () => ({ ...(await vi.importActual('@/store/session')), setSessionOwnerHint }))

const IMAGES = 50
const art = { profile: 'design', session_id: 'art', session_title: 'Moodboard' }

const shots = (count = IMAGES) =>
  Array.from({ length: count }, (_, index) =>
    libraryRow(`/out/shot-${String(index).padStart(2, '0')}.png`, { ...art, timestamp: 1000 + index })
  )

const brief = libraryRow('/out/brief.md', { ...art, timestamp: 2000 })
const list = (...items: ReturnType<typeof libraryRow>[]) => getLibraryItems.mockResolvedValue({ items })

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
  Element.prototype.scrollIntoView ??= () => undefined
  list(...shots(), brief)
  vi.stubGlobal('hermesDesktop', {
    readFileText: vi.fn().mockResolvedValue({ path: '/out/brief.md', text: '# Brief\n\nLaunch checklist ready.' }),
    saveGatewayFile: vi.fn().mockResolvedValue({ saved: true }),
    api: vi.fn().mockImplementation((req: { path?: string }) =>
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
  _resetLibraryItemsForTests()
  $connection.set(null)
})

const mount = (path = '/') =>
  render(
    <MemoryRouter initialEntries={[path]}>
      <LibraryPage />
    </MemoryRouter>
  )

const pick = async (filter: string, option: string) => {
  fireEvent.click(screen.getByRole('button', { name: 'Filters' }))
  fireEvent.keyDown(screen.getByRole('combobox', { name: filter }), { key: 'ArrowDown' })
  fireEvent.click(await screen.findByRole('option', { name: option }))
}

it.each(['file://nas/share/', String.raw`\\nas\share` + '\\'])(
  'reads only the selected share image in preview and full size: %s',
  async root => {
    list(libraryRow(`${root}chart.png`, art), libraryRow(`${root}neighbor.png`, { ...art, timestamp: 1001 }))
    const src = 'data:image/png;base64,AA=='
    const readFileDataUrl = vi.fn(async () => src)
    vi.stubGlobal('hermesDesktop', { readFileDataUrl })
    mount('/?tab=media')
    const chart = await screen.findByRole('button', { name: /chart\.png/ })
    expect(screen.getByRole('button', { name: /neighbor\.png/ })).toBeTruthy()
    fireEvent.click(chart)
    await screen.findByRole('heading', { name: 'chart.png' })
    readFileDataUrl.mockClear()
    fireEvent.click(await screen.findByRole('button', { name: 'Open full size' }))
    const dialog = await screen.findByRole('dialog', { name: 'chart.png' })
    expect((await within(dialog).findByAltText('chart.png')).getAttribute('src')).toBe(src)
    expect(readFileDataUrl.mock.calls).toEqual([[String.raw`\\nas\share\chart.png`, undefined]])
  }
)

it("shows a Docker agent's image at the host path this computer has it under", async () => {
  list(libraryRow('/workspace/chart.png', art))
  const src = 'data:image/png;base64,AA=='
  const api = vi.fn(async (_request: { path: string; profile?: string }) => ({ mtimeMs: 1, path: '/host/chart.png' }))
  vi.stubGlobal('hermesDesktop', {
    api,
    getConnection: async () => ({ mode: 'local' }),
    getConnectionFor: async () => ({ mode: 'local' }),
    readFileDataUrl: async (path: string) => (path === '/host/chart.png' ? src : { error: 'ENOENT', ok: false })
  })
  const { container } = mount('/?tab=media')

  await waitFor(() => expect(container.querySelector('[data-slot="library-thumb"] img')?.getAttribute('src')).toBe(src))
  expect(api.mock.calls.map(([request]) => request).find(request => request.path.startsWith('/api/fs/'))).toMatchObject({
    path: '/api/fs/stat?path=%2Fworkspace%2Fchart.png&session_id=art',
    profile: 'design'
  })
})

it('gives each kind that has something a tab with its count, and a kind that has nothing no tab', async () => {
  mount('/?tab=media')

  const tabs = await screen.findByRole('tablist', { name: 'Library' })
  await waitFor(() => expect(within(tabs).getByRole('tab', { name: /Images and videos,\s*50/ })).toBeTruthy())
  expect(
    within(tabs)
      .getAllByRole('tab')
      .map(tab => tab.textContent?.replace(/\d+$/, ''))
  ).toEqual(['All', 'Images and videos', 'Documents'])
  expect(within(tabs).getByRole('tab', { name: /All,\s*51/ })).toBeTruthy()
  expect(screen.getByText('1–48 of 50 images and videos')).toBeTruthy()

  fireEvent.click(screen.getByRole('button', { name: 'Page 2' }))
  expect(screen.getByText('49–50 of 50 images and videos')).toBeTruthy()
  expect(screen.getAllByRole('button', { name: /^shot-\d+\.png/ })).toHaveLength(2)
})

it('opens an item’s chat on the machine and profile that own it', async () => {
  $connection.set({ connectionId: 'studio', mode: 'remote' } as never)
  mount('/?tab=document')

  fireEvent.click(await screen.findByRole('button', { name: /Moodboard/ }))

  expect(getLibraryItems).toHaveBeenCalledWith('studio')
  expect(setSessionOwnerHint).toHaveBeenCalledWith('art', { connectionId: 'studio', profile: 'design' })
  expect(openSessionFromPicker).toHaveBeenCalledWith('art', expect.any(Function))
})

it('steps through an image preview with the arrows, enlarges it, and Escape closes one layer at a time', async () => {
  mount('/?tab=media')

  fireEvent.click(await screen.findByRole('button', { name: /^shot-49\.png/ }))
  expect(screen.getByText('1 of 50')).toBeTruthy()

  fireEvent.keyDown(screen.getByText('1 of 50'), { key: 'ArrowRight' })
  expect(screen.getByRole('heading', { name: 'shot-48.png' })).toBeTruthy()

  const enlarge = await screen.findByRole('button', { name: 'Open full size' })
  enlarge.focus()
  fireEvent.click(enlarge)
  const dialog = await screen.findByRole('dialog', { name: 'shot-48.png' })

  fireEvent.click(within(dialog).getByRole('button', { name: 'Download' }))
  await waitFor(() =>
    expect(window.hermesDesktop.saveGatewayFile).toHaveBeenCalledWith(
      expect.objectContaining({ path: '/out/shot-48.png', profile: 'design', sessionId: 'art' })
    )
  )

  fireEvent.keyDown(dialog, { key: 'Escape' })
  await waitFor(() => expect(screen.queryByRole('dialog')).toBeNull())
  await waitFor(() => expect(document.activeElement).toBe(screen.getByRole('button', { name: 'Open full size' })))

  fireEvent.keyDown(screen.getByRole('button', { name: 'Open full size' }), { key: 'Escape' })
  expect(screen.queryByText(/of 50$/)).toBeNull()
  expect(screen.getByText('1–48 of 50 images and videos')).toBeTruthy()
})

it('says when the library could not be checked, and Try again checks again', async () => {
  getLibraryItems.mockRejectedValueOnce(new Error('offline'))
  mount()

  const alert = await screen.findByRole('alert')
  expect(within(alert).getByText('The library could not load')).toBeTruthy()

  await act(async () => fireEvent.click(within(alert).getByRole('button', { name: 'Try again' })))

  await waitFor(() => expect(screen.queryByRole('alert')).toBeNull())
  expect(getLibraryItems).toHaveBeenCalledTimes(2)
  expect(await screen.findByRole('button', { name: /brief\.md/ })).toBeTruthy()
})

it('shelves one row of each kind on All, each counting what its View all opens, and keeps a file that is not on this disk', async () => {
  list(...shots(3), brief, libraryRow('/workspace/render.pdf', { ...art, missing: true, timestamp: 3000 }))
  mount('/')

  const documents = await screen.findByRole('button', { name: 'View all: Documents' })
  expect(screen.getByRole('heading', { name: 'Images and videos 3' })).toBeTruthy()
  expect(screen.getByRole('heading', { name: 'Documents 2' })).toBeTruthy()
  expect(within(screen.getByRole('button', { name: /render\.pdf/ })).getByText('Not on this machine')).toBeTruthy()

  fireEvent.click(documents)

  expect(await screen.findByRole('tab', { name: /Documents,\s*2/, selected: true })).toBeTruthy()
  expect(screen.getByRole('button', { name: 'brief.md' })).toBeTruthy()
  expect(screen.queryByRole('button', { name: /^shot-/ })).toBeNull()
})

it('keeps the same matches from All through View all and across tabs', async () => {
  mount()
  const search = await screen.findByPlaceholderText('Search library')
  await screen.findByRole('button', { name: /brief\.md/ })
  fireEvent.change(search, { target: { value: 'shot-2' } })
  await screen.findByRole('heading', { name: 'Images and videos 10' })
  expect(screen.getByRole('tab', { name: /All,\s*10/ })).toBeTruthy()
  fireEvent.click(screen.getByRole('button', { name: 'View all: Images and videos' }))
  await screen.findByText('1–10 of 10 images and videos')
  expect(screen.getByRole('tab', { name: /Documents,\s*0/ })).toBeTruthy()
  fireEvent.change(screen.getByPlaceholderText('Search images and videos'), { target: { value: '' } })
  await screen.findByText('1–48 of 50 images and videos')
})

it('holds what arrives while the page is being read behind a control, and shows it when asked', async () => {
  list(...shots(2))
  mount('/?tab=media')
  await screen.findByRole('button', { name: /^shot-01\.png/ })

  // A turn finished in some chat and the gateway now lists one more image.
  list(...shots(3))
  await act(async () => noteLibraryChanged())

  const waiting = await screen.findByRole('button', { name: '1 new' })
  expect(screen.queryByRole('button', { name: /^shot-02\.png/ })).toBeNull()
  expect(screen.getByRole('tab', { name: /Images and videos,\s*2/ })).toBeTruthy()

  fireEvent.click(waiting)

  expect(await screen.findByRole('button', { name: /^shot-02\.png/ })).toBeTruthy()
  expect(screen.queryByRole('button', { name: '1 new' })).toBeNull()

  // Refresh is the reader asking: what it finds shows at once.
  list(...shots(4))
  await act(async () => fireEvent.click(screen.getByRole('button', { name: 'Refresh' })))

  expect(await screen.findByRole('button', { name: /^shot-03\.png/ })).toBeTruthy()
  expect(screen.queryByRole('button', { name: /new$/ })).toBeNull()

  // Replies that finish while the list is being read: the read under way began before them, so the
  // list is asked for once more, however many finished.
  const reading = (items: ReturnType<typeof libraryRow>[]) => {
    let answer = () => {}

    getLibraryItems.mockClear()
    getLibraryItems.mockReturnValueOnce(new Promise(resolve => (answer = () => resolve({ items }))))

    return () => act(async () => answer())
  }

  let answer = reading(shots(4))

  list(...shots(5))
  act(() => {
    noteLibraryChanged()
    noteLibraryChanged()
    noteLibraryChanged()
  })
  await answer()

  expect(await screen.findByRole('button', { name: '1 new' })).toBeTruthy()
  expect(getLibraryItems).toHaveBeenCalledTimes(2)

  // The reader refreshes while a read they did not ask for is under way: what the list holds after
  // their keypress shows at once.
  answer = reading(shots(5))
  list(...shots(6))
  act(() => noteLibraryChanged())
  fireEvent.keyDown(screen.getByRole('tab', { name: /Images and videos/ }), { key: 'r' })
  await answer()

  expect(await screen.findByRole('button', { name: /^shot-05\.png/ })).toBeTruthy()
  expect(screen.queryByRole('button', { name: /new$/ })).toBeNull()
  expect(getLibraryItems).toHaveBeenCalledTimes(2)

  // The page opens while such a read is under way: nobody was reading, so its answer shows at once.
  cleanup()
  answer = reading(shots(7))
  act(() => noteLibraryChanged())
  mount('/?tab=media')
  await answer()

  expect(await screen.findByRole('button', { name: /^shot-06\.png/ })).toBeTruthy()
  expect(screen.queryByRole('button', { name: /new$/ })).toBeNull()
  expect(getLibraryItems).toHaveBeenCalledTimes(1)
})

it('an answer from before its connection was changed fills nothing, on screen or kept', async () => {
  list(...shots(2))
  mount('/?tab=media')
  await screen.findByRole('button', { name: /^shot-01\.png/ })

  // A slow read of the old machine is under way when Settings points the connection somewhere else.
  let answer = () => {}

  getLibraryItems.mockReturnValueOnce(new Promise(resolve => (answer = () => resolve({ items: shots(3) }))))
  act(() => noteLibraryChanged())
  act(() => forgetLibraryItems('local'))
  getLibraryItemsFresh.mockResolvedValue({ items: [brief] })
  await act(async () => answer())

  expect(window.localStorage.getItem('hermes.desktop.libraryItems.v1') ?? '').not.toContain('shot-')
  expect(screen.queryByRole('button', { name: /^shot-/ })).toBeNull()

  // The next read is of the new machine, and does not share a request with the old one.
  await act(async () => refreshLibraryItems('refresh'))
  expect(getLibraryItemsFresh).toHaveBeenCalledTimes(1)
  expect(window.localStorage.getItem('hermes.desktop.libraryItems.v1')).toContain('brief.md')
})

it('clears a source filter whose chat went away on refresh instead of hiding every item', async () => {
  const keep = libraryRow('/out/art.png', {
    profile: 'design',
    session_id: 'art',
    session_title: 'Keep',
    timestamp: 2000
  })
  list(keep, libraryRow('/out/gone.png', { profile: 'design', session_id: 'gone', session_title: 'Gone' }))
  mount()
  await screen.findByRole('button', { name: /^art\.png/ })
  await pick('All chats', 'Gone')
  await waitFor(() => expect(screen.queryByRole('button', { name: /^art\.png/ })).toBeNull())

  list(keep)
  await act(async () => fireEvent.click(screen.getByRole('button', { name: 'Refresh' })))

  await waitFor(() => expect(screen.queryByRole('button', { name: 'Clear filters' })).toBeNull())
  expect(screen.getByRole('combobox', { name: 'All chats' }).textContent).toBe('All chats')
  expect(await screen.findByRole('button', { name: /^art\.png/ })).toBeTruthy()
})

it('closes a preview whose image went away, and opens the next image on the stage', async () => {
  mount('/?tab=media')

  fireEvent.click(await screen.findByRole('button', { name: /^shot-49\.png/ }))
  fireEvent.click(await screen.findByRole('button', { name: 'Open full size' }))
  await screen.findByRole('dialog', { name: 'shot-49.png' })

  // The chat was deleted: the gateway's next list no longer names its images.
  list(brief)
  await act(async () => refreshLibraryItems('refresh'))
  await waitFor(() => expect(screen.queryByRole('dialog')).toBeNull())

  list(...shots(), brief)
  await act(async () => fireEvent.click(screen.getByRole('button', { name: 'Refresh' })))
  // The image is back in the list; its preview and full-window view do not reopen by themselves.
  fireEvent.click(await screen.findByRole('button', { name: /^shot-48\.png/ }))

  expect(screen.getByRole('heading', { name: 'shot-48.png' })).toBeTruthy()
  expect(screen.queryByRole('dialog')).toBeNull()
})

it('keeps a filtered source’s own older mention of a repeated image previewable', async () => {
  list(
    libraryRow('/out/shared.png', { profile: 'design', session_id: 'art', session_title: 'Newer', timestamp: 2000 }),
    libraryRow('/out/shared.png', { profile: 'design', session_id: 'old', session_title: 'Older' })
  )
  mount('/?tab=media')
  await screen.findByRole('button', { name: /^shared\.png/ })

  // The list keeps only the newest mention of the shared image; this source lists its own older one.
  await pick('All chats', 'Older')
  fireEvent.click(await screen.findByRole('button', { name: /^shared\.png/ }))

  expect(await screen.findByRole('heading', { name: 'shared.png' })).toBeTruthy()
  expect(screen.getByRole('button', { name: 'Open full size' })).toBeTruthy()
})

it('previews markdown files inline in Library with Rendered/Source toggle and Escape back to the list (HADESK-96)', async () => {
  const { container } = mount('/?tab=document')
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

it('keeps the item details copy path control on the path row, not in the left padding (HADESK-274)', async () => {
  mount('/?tab=document')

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

it('searches inside only the files the source filters keep', async () => {
  list(
    libraryRow('/out/art.md', { profile: 'design', session_id: 'art', session_title: 'Here', timestamp: 2000 }),
    libraryRow('/out/bx.md', { profile: 'other', session_id: 'bx', session_title: 'Elsewhere' })
  )
  const readFileText = vi.fn(async (path: string) => ({ path, text: 'Cobalt orchard' }))
  vi.stubGlobal('hermesDesktop', {
    api: vi.fn(async (request: { path: string }) =>
      request.path.includes('/api/fs/read-text')
        ? { path: '/out/bx.md', text: 'Cobalt orchard' }
        : 'data:image/png;base64,AA=='
    ),
    readFileText
  })

  mount('/?tab=document')
  await screen.findByRole('button', { name: 'art.md' })
  fireEvent.change(screen.getByPlaceholderText('Search documents'), { target: { value: 'cobalt' } })

  // Both files hold the phrase, so both are offered...
  fireEvent.click(await screen.findByRole('button', { name: 'Search inside 2 text files' }))
  await screen.findByText('Searched 2 text files.')
  expect(window.document.querySelectorAll('.library-text-hit')).toHaveLength(2)

  // ...until a source filter leaves one of them out: the search for the old list ends with it.
  await pick('All agents', 'other')
  expect(await screen.findByRole('button', { name: 'Search inside 1 text file' })).toBeTruthy()
  expect(screen.queryByText('Inside files')).toBeNull()

  readFileText.mockClear()
  fireEvent.click(screen.getByRole('button', { name: 'Search inside 1 text file' }))
  await screen.findByText('Searched 1 text file.')
  expect(readFileText.mock.calls.map(([path]) => path)).toEqual(['/out/bx.md'])
  expect(window.document.querySelectorAll('.library-text-hit')).toHaveLength(1)
})
