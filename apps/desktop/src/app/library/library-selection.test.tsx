import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { strFromU8, unzipSync } from 'fflate'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { takeSessionDraft } from '@/store/composer'
import { _resetLibraryItemsForTests } from '@/store/library-items'
import { $notifications, clearNotifications } from '@/store/notifications'
import { $connection, $selectedStoredSessionId } from '@/store/session'
import { $shellChoice } from '@/store/shell-variant'

import { libraryRow } from './library-items.test-util'
import { LibraryPage } from './library-page'

const getLibraryItems = vi.hoisted(() => vi.fn())

vi.mock('@/api/library-items', () => ({ getLibraryItems }))

const FILES: Record<string, string> = { '/a/notes.md': 'from a', '/b/notes.md': 'from b' }
const saved: Blob[] = []
const api = vi.fn()

/** What two chats made: a file of the same name each, and one that is gone from the disk. */
const made = (profileOfB = 'default') => ({
  items: [
    libraryRow('/a/notes.md', { session_id: 'chat-a', session_title: 'chat-a', timestamp: 2000 }),
    libraryRow('/b/notes.md', { profile: profileOfB, session_id: 'chat-b', session_title: 'chat-b', timestamp: 2000 }),
    libraryRow('/b/gone.csv', { profile: profileOfB, session_id: 'chat-b', session_title: 'chat-b' })
  ]
})

beforeEach(() => {
  $shellChoice.set(true)
  $connection.set({ connectionId: 'local', mode: 'local', profile: 'default' } as never)
  getLibraryItems.mockResolvedValue(made())
  api.mockImplementation(async ({ path }: { path: string }) => {
    const file = new URL(path, 'http://gateway').searchParams.get('path') ?? ''

    if (!(file in FILES)) {
      throw new Error('404')
    }

    return path.startsWith('/api/fs/stat')
      ? { mtimeMs: 1, stamp: `stamp:${file}` }
      : { dataUrl: `data:text/markdown;base64,${btoa(FILES[file] ?? '')}` }
  })
  vi.stubGlobal('hermesDesktop', { api })
  saved.length = 0
  vi.spyOn(URL, 'createObjectURL').mockImplementation(blob => {
    saved.push(blob as Blob)

    return 'blob:zip'
  })
  vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(() => undefined)
})

afterEach(() => {
  cleanup()
  clearNotifications()
  $shellChoice.set(null)
  $connection.set(null)
  $selectedStoredSessionId.set(null)
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
  window.localStorage.clear()
  _resetLibraryItemsForTests()
})

async function selectAll(count: number) {
  render(
    <MemoryRouter initialEntries={['/?tab=document']}>
      <LibraryPage />
    </MemoryRouter>
  )
  await waitFor(() => expect(screen.getAllByRole('checkbox')).toHaveLength(count))
  const boxes = screen.getAllByRole('checkbox')
  fireEvent.click(boxes[0]!)
  fireEvent.click(boxes.at(-1)!, { shiftKey: true })
  expect(screen.getByText(`${count} selected`)).toBeTruthy()
}

it('zips a shift-selected range, keeps both files that share a name, and names the one it could not read', async () => {
  await selectAll(3)
  fireEvent.click(screen.getByRole('button', { name: 'Download ZIP' }))

  await waitFor(() => expect(saved).toHaveLength(1))
  const entries = unzipSync(new Uint8Array(await saved[0]!.arrayBuffer()))
  expect(Object.keys(entries).sort()).toEqual(['notes (2).md', 'notes.md'])
  expect(
    Object.values(entries)
      .map(bytes => strFromU8(bytes))
      .sort()
  ).toEqual(['from a', 'from b'])
  expect($notifications.get().map(note => note.message)).toEqual([expect.stringContaining('gone.csv')])
})

it('attaches all selected files or none, and keeps the selection when one cannot be read', async () => {
  $selectedStoredSessionId.set('chat-a')
  await selectAll(3)
  fireEvent.click(screen.getByRole('button', { name: 'Attach to draft' }))
  await waitFor(() => expect($notifications.get()).toHaveLength(1))
  expect(takeSessionDraft('chat-a').attachments).toEqual([])
  expect(screen.getByText('3 selected')).toBeTruthy()

  fireEvent.click(screen.getByRole('checkbox', { name: 'Select gone.csv' }))
  fireEvent.click(screen.getByRole('button', { name: 'Attach to draft' }))
  await waitFor(() => expect(takeSessionDraft('chat-a').attachments).toHaveLength(2))
  expect(
    takeSessionDraft('chat-a')
      .attachments.map(chip => chip.libraryRevision?.stamp)
      .sort()
  ).toEqual(['stamp:/a/notes.md', 'stamp:/b/notes.md'])
  await waitFor(() => expect(screen.queryByRole('toolbar', { name: 'Selected items' })).toBeNull())
})

it('checks the copy of the profile it is shown for, when a copied chat names the same file in another profile', async () => {
  getLibraryItems.mockResolvedValue({
    items: ['default', 'work'].map(profile =>
      libraryRow('/a/notes.md', { profile, session_id: 'chat-a', session_title: 'chat-a', timestamp: 2000 })
    )
  })
  render(
    <MemoryRouter initialEntries={['/?tab=document']}>
      <LibraryPage />
    </MemoryRouter>
  )
  await waitFor(() => expect(screen.getAllByRole('checkbox')).toHaveLength(2))
  fireEvent.click(screen.getAllByRole('checkbox')[0]!)

  expect(screen.getByText('1 selected')).toBeTruthy()
  expect(screen.getAllByRole('checkbox').map(box => box.getAttribute('data-state'))).toEqual(['checked', 'unchecked'])
})

it('refuses files of two profiles before reading either', async () => {
  getLibraryItems.mockResolvedValue(made('work'))
  await selectAll(3)
  api.mockClear()
  fireEvent.click(screen.getByRole('button', { name: 'Ask in new chat' }))

  await waitFor(() => expect($notifications.get()).toHaveLength(1))
  expect($notifications.get()[0]?.message).toContain('different machines or profiles')
  expect(api).not.toHaveBeenCalled()
})
