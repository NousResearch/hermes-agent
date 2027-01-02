import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { _resetLibraryItemsForTests, type IndexedChat } from '@/store/library-items'
import { $connection } from '@/store/session'
import { $shellChoice } from '@/store/shell-variant'

import type { ArtifactRecord } from '../artifacts/artifact-utils'

import { chatOfItem } from './library-actions'
import { libraryRow } from './library-items.test-util'
import { LibraryPage } from './library-page'
import { findExcerpt, phrasePattern, scanTextFiles, type TextScanProgress } from './library-text-search'
import { hitsOnTheirMachines } from './use-library-text-search'

const getLibraryItems = vi.hoisted(() => vi.fn())

vi.mock('@/api/library-items', () => ({ getLibraryItems }))

vi.mock('@/lib/platform', async importOriginal => ({
  ...(await importOriginal<object>()),
  isBrowserHostedDesktop: vi.fn(() => false)
}))

type Request = { connectionId?: string; path?: string; profile?: string }
type Read = (path: string) => Promise<unknown>

let reads: Request[] = []
let read: Read

const fileOf = (request: Request) => new URLSearchParams(request.path?.split('?')[1]).get('path') ?? ''

beforeEach(() => {
  $shellChoice.set(true)
  reads = []
  read = async path => ({
    path,
    text: path === '/out/brief.md' ? '# Brief\n\nPick the Cobalt\norchard for the cover.' : 'Nothing here.',
    truncated: path === '/out/huge.log.txt'
  })
  // The window is connected to the machine whose list this is.
  $connection.set({ connectionId: 'studio', mode: 'remote' } as never)
  getLibraryItems.mockResolvedValue({
    items: [
      '/out/brief.md',
      '/out/huge.log.txt',
      '/out/gone.md',
      String.raw`\\\\nas\share\plan.md`,
      '/out/deck.pdf',
      '/out/shot.png'
    ].map((path, index) =>
      libraryRow(path, { profile: 'design', session_id: 'art', session_title: 'Moodboard', timestamp: 2000 - index })
    )
  })
  vi.stubGlobal('hermesDesktop', {
    api: vi.fn(async (request: Request) => {
      if (!request.path?.includes('/api/fs/read-text')) {
        return 'data:image/png;base64,AA=='
      }

      reads.push(request)

      if (fileOf(request) === '/out/gone.md') {
        throw new Error('gone')
      }

      return read(fileOf(request))
    })
  })
})

afterEach(() => {
  cleanup()
  $connection.set(null)
  $shellChoice.set(null)
  vi.clearAllMocks()
  vi.unstubAllGlobals()
  window.localStorage.clear()
  _resetLibraryItemsForTests()
})

async function search(phrase: string) {
  render(
    <MemoryRouter initialEntries={['/']}>
      <LibraryPage />
    </MemoryRouter>
  )
  await screen.findByText('brief.md')
  type(phrase)

  return screen.findByRole('button', { name: 'Search inside 4 text files' })
}

const type = (phrase: string) =>
  fireEvent.change(screen.getByLabelText('Search library'), { target: { value: phrase } })

it('reads listed text files only when asked, from their own machine, and opens what it finds', async () => {
  const start = await search('cobalt orchard')

  expect(screen.getByText('No matches')).toBeTruthy()
  expect(reads).toEqual([])

  fireEvent.click(start)
  expect(window.document.activeElement?.textContent).toBe('Stop')
  expect(await screen.findByText('Searched 4 text files.')).toBeTruthy()
  expect(window.document.activeElement?.textContent).toBe('Search again')
  expect(reads.map(fileOf).sort()).toEqual(['/out/brief.md', '/out/gone.md', '/out/huge.log.txt'])
  expect(reads.every(request => request.connectionId === 'studio' && request.profile === 'design')).toBe(true)

  // What it could not search is named, not passed off as "no match".
  expect(screen.getByText('3 files not fully searched')).toBeTruthy()
  expect(screen.getByText('too large, only the first part was searched')).toBeTruthy()
  expect(screen.getByText('couldn’t be read as text')).toBeTruthy()
  expect(screen.getByText('on a network share, not opened')).toBeTruthy()

  // The phrase crosses a line break in the file and is not in its name.
  fireEvent.click(screen.getByRole('button', { name: /brief\.md.*Pick the Cobalt orchard for the cover/ }))
  fireEvent.keyDown(await screen.findByRole('heading', { name: 'brief.md' }), { key: 'Escape' })
  await waitFor(() => expect(window.document.activeElement?.textContent).toContain('Cobalt orchard'))
  expect(JSON.stringify({ ...window.localStorage })).not.toContain('Cobalt')
})

it('drops a search whose phrase changed while files were still being read', async () => {
  const waiting: (() => void)[] = []
  read = path => new Promise(resolve => waiting.push(() => resolve({ path, text: 'Cobalt orchard, quartz' })))
  fireEvent.click(await search('cobalt'))
  await waitFor(() => expect(waiting).toHaveLength(2))

  type('quartz')
  await screen.findByRole('button', { name: 'Search inside 4 text files' })
  await act(async () => waiting.forEach(finish => finish()))

  expect(screen.queryByText(/Cobalt orchard/)).toBeNull()
  expect(screen.getByRole('button', { name: 'Search inside 4 text files' })).toBeTruthy()

  // Typing the first phrase again offers a new search, not the abandoned one.
  type('cobalt')
  expect(await screen.findByRole('button', { name: 'Search inside 4 text files' })).toBeTruthy()
  expect(screen.queryByText('Searching inside files…')).toBeNull()
})

it('keeps both the match and the partial-read notice for a cut-short file', async () => {
  read = path => Promise.resolve({ path, text: 'Cobalt orchard note', truncated: path === '/out/huge.log.txt' })

  fireEvent.click(await search('cobalt orchard'))
  await screen.findByText('Searched 4 text files.')

  const hits = [...window.document.querySelectorAll<HTMLElement>('.library-text-hits .library-text-hit')]
  expect(hits).toHaveLength(2)
  expect(hits.every(hit => hit.textContent?.includes('Cobalt orchard'))).toBe(true)

  // Finding the phrase in the part that was read does not excuse the part that was not.
  const problems = screen.getByText('3 files not fully searched').closest<HTMLElement>('details')!
  expect(within(problems).getByText('/huge.log.txt')).toBeTruthy()
  expect(within(problems).getByText('too large, only the first part was searched')).toBeTruthy()
})

it('hides "No matches" only where inside-file hits are shown, and searches the files of the tab in front', async () => {
  // The tab press scrolls its own button into view; jsdom has no scrollIntoView.
  Element.prototype.scrollIntoView = vi.fn()

  // One more file holds the phrase: a JSON file, which is listed under Other.
  const listed = (await getLibraryItems()) as { items: ReturnType<typeof libraryRow>[] }
  const others = read

  getLibraryItems.mockResolvedValue({
    items: [...listed.items, libraryRow('/out/data.json', { profile: 'design', session_id: 'art', timestamp: 1000 })]
  })
  read = async path => (path === '/out/data.json' ? { path, text: '{"cover": "Cobalt orchard"}' } : others(path))
  render(
    <MemoryRouter initialEntries={['/']}>
      <LibraryPage />
    </MemoryRouter>
  )
  await screen.findByText('brief.md')
  type('cobalt orchard')
  fireEvent.click(await screen.findByRole('button', { name: 'Search inside 5 text files' }))
  await screen.findByText('Searched 5 text files.')
  expect(screen.queryByText('No matches')).toBeNull()

  // An image's tab has no room for a passage found in a text file.
  fireEvent.click(screen.getByRole('tab', { name: /^Images and videos/ }))
  expect(await screen.findByText('No matches')).toBeTruthy()

  // Another tab ends that search. Documents offers its own files, and reads none of Other's.
  fireEvent.click(screen.getByRole('tab', { name: /^Documents/ }))
  reads = []
  fireEvent.click(await screen.findByRole('button', { name: 'Search inside 4 text files' }))
  await screen.findByText('Searched 4 text files.')
  expect(reads.map(fileOf)).not.toContain('/out/data.json')
  expect(screen.getByRole('button', { name: /brief\.md.*Cobalt orchard/ })).toBeTruthy()
  expect(screen.queryByRole('button', { name: /data\.json/ })).toBeNull()
})

it('searches a file an agent on another machine wrote here on this computer', async () => {
  const readFileText = vi.fn(async (path: string) => ({ path, text: 'Cobalt orchard, quartz' }))
  const api = vi.fn(async () => {
    throw new Error('the gateway must not be asked')
  })

  vi.stubGlobal('hermesDesktop', {
    api,
    normalizePreviewTarget: vi.fn(async () => ({ kind: 'file', path: '/home/me/notes.md', previewKind: 'text' })),
    readFileText
  })
  $connection.set({ connectionId: 'local', mode: 'local' } as never)

  const item: ArtifactRecord = {
    href: '',
    id: 'notes',
    kind: 'file',
    label: 'notes.md',
    onUserDevice: true,
    profile: 'design',
    sessionId: 'art',
    sessionTitle: 'Moodboard',
    timestamp: 1,
    value: '/agent/notes.md'
  }
  const chat: IndexedChat = {
    connectionId: 'studio',
    items: [],
    key: 'studio:design:art',
    lastActive: 10,
    profile: 'design',
    sessionId: 'art',
    title: 'Moodboard'
  }

  const progress: TextScanProgress[] = []
  await scanTextFiles({
    chats: { [chat.key]: chat },
    files: [item],
    onProgress: next => progress.push(next),
    phrase: 'cobalt',
    signal: new AbortController().signal
  })

  // This disk holds the agent's copy, so it is read here rather than over that agent's gateway.
  expect(readFileText).toHaveBeenCalledWith('/home/me/notes.md', { automatic: true })
  expect(api).not.toHaveBeenCalled()
  expect(progress.at(-1)?.hits[0]?.excerpt.match).toBe('Cobalt')
  // The hit keeps its own machine, which a later refresh of the list cannot tell it otherwise.
  expect(progress.at(-1)?.hits[0]?.machine).toBe('studio')
})

it('reads a container path again at the host path this computer has it under', async () => {
  const host = '/Users/me/.hermes/sandboxes/box/workspace/notes.md'
  const readFileText = vi.fn(async (path: string) =>
    path === '/workspace/notes.md'
      ? { error: 'missing', message: 'File read failed', ok: false }
      : { path, text: 'Sailing notes' }
  )
  const api = vi.fn(async (request: { path: string }) => {
    if (request.path.startsWith('/api/fs/stat')) {
      return { mtimeMs: 1, path: host }
    }

    throw new Error(`unexpected ${request.path}`)
  })

  vi.stubGlobal('hermesDesktop', { api, getConnection: vi.fn(async () => ({ mode: 'local' })), readFileText })
  $connection.set({ connectionId: 'local', mode: 'local' } as never)

  const item: ArtifactRecord = {
    href: '',
    id: 'notes',
    kind: 'file',
    label: 'notes.md',
    profile: 'design',
    sessionId: 'art',
    sessionTitle: 'Moodboard',
    timestamp: 1,
    value: '/workspace/notes.md'
  }
  const chat: IndexedChat = {
    connectionId: 'local',
    items: [],
    key: 'local:design:art',
    lastActive: 10,
    profile: 'design',
    sessionId: 'art',
    title: 'Moodboard'
  }

  const progress: TextScanProgress[] = []
  await scanTextFiles({
    chats: { [chat.key]: chat },
    files: [item],
    onProgress: next => progress.push(next),
    phrase: 'sailing',
    signal: new AbortController().signal
  })

  // The sandbox path is not on this disk; its file is, where the gateway maps it.
  expect(readFileText).toHaveBeenNthCalledWith(1, '/workspace/notes.md', { automatic: true })
  expect(readFileText).toHaveBeenNthCalledWith(2, host, { automatic: true })
  expect(progress.at(-1)?.hits[0]?.excerpt.match).toBe('Sailing')
})

it("names a local chat's own machine when the window is connected to another one", async () => {
  const api = vi.fn(async (_request: unknown) => ({ path: '/out/notes.md', text: 'Cobalt orchard' }))

  vi.stubGlobal('hermesDesktop', { api })
  $connection.set({ connectionId: 'box', mode: 'remote', profile: 'shipping' } as never)

  const item: ArtifactRecord = {
    href: '',
    id: 'notes',
    kind: 'file',
    label: 'notes.md',
    profile: 'design',
    sessionId: 'here',
    sessionTitle: 'Here',
    timestamp: 1,
    value: '/out/notes.md'
  }
  const chat: IndexedChat = {
    connectionId: 'local',
    items: [],
    key: 'local:design:here',
    lastActive: 10,
    profile: 'design',
    sessionId: 'here',
    title: 'Here'
  }

  await scanTextFiles({
    chats: { [chat.key]: chat },
    files: [item],
    onProgress: () => undefined,
    phrase: 'cobalt',
    signal: new AbortController().signal
  })

  // The chat's file is on this computer, so the read names `local` rather than the window's machine.
  expect(api.mock.calls[0]?.[0]).toMatchObject({ connectionId: 'local', profile: 'design' })
})

it('reads a kept hit on its own machine after a refresh replaces the records', () => {
  const record = (at: number, profile = 'design'): ArtifactRecord => ({
    href: '',
    id: 'art:/out/notes.md',
    kind: 'file',
    label: 'notes.md',
    profile,
    sessionId: 'art',
    sessionTitle: 'Moodboard',
    timestamp: at,
    value: '/out/notes.md'
  })
  const chat = (connectionId: string, profile = 'design'): IndexedChat => ({
    connectionId,
    items: [record(1, profile)],
    key: `${connectionId}:${profile}:art`,
    lastActive: 10,
    profile,
    sessionId: 'art',
    title: 'Moodboard'
  })
  const chats = { local: chat('local'), studio: chat('studio'), second: chat('studio', 'other') }
  const found = { before: '', match: 'Cobalt', after: '' }
  const kept = [
    { excerpt: found, item: record(0), machine: 'studio', profile: 'design' },
    { excerpt: found, item: record(0), machine: 'studio', profile: 'other' },
    { excerpt: found, item: record(0), machine: 'gone', profile: 'design' }
  ]

  // The machine and the profile both hold that id: only the owner a hit was read from may name it.
  const [first, second] = hitsOnTheirMachines(kept, chats)

  expect(kept[0]?.item).not.toBe(first?.item)
  expect(first?.item).toBe(chats.studio.items[0])
  expect(chatOfItem(chats, first!.item)?.connectionId).toBe('studio')
  expect(second?.item).toBe(chats.second.items[0])
  expect(chatOfItem(chats, second!.item)?.profile).toBe('other')
  expect(hitsOnTheirMachines([kept[2]!], chats)).toEqual([])
})

it('quotes the passage around a match without splitting an emoji', () => {
  const excerpt = findExcerpt(`${'🌲'.repeat(80)}x a.b ${'🌲'.repeat(80)}`, phrasePattern('A.B'))

  expect(excerpt?.match).toBe('a.b')
  // Throws on half an emoji.
  expect(encodeURIComponent(`${excerpt?.before}${excerpt?.after}`)).toContain('%F0%9F%8C%B2')
  expect(findExcerpt('axb', phrasePattern('a.b'))).toBeNull()
})
