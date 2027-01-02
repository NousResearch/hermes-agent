import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { strFromU8, unzipSync } from 'fflate'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { takeSessionDraft } from '@/store/composer'
import { _resetItemIndexForTests } from '@/store/item-index'
import { $notifications, clearNotifications } from '@/store/notifications'
import { $connection, $selectedStoredSessionId } from '@/store/session'
import { $shellChoice } from '@/store/shell-variant'

import { LibraryPage } from './library-page'

const listAllProfileSessions = vi.hoisted(() => vi.fn())
const getSessionMessages = vi.hoisted(() => vi.fn())

vi.mock('@/hermes', async () => ({
  ...(await vi.importActual('@/hermes')),
  listAllProfileSessions,
  getSessionMessages
}))

const FILES: Record<string, string> = { '/a/notes.md': 'from a', '/b/notes.md': 'from b' }
const saved: Blob[] = []
const api = vi.fn()

const session = (id: string, profile = 'default') => ({
  connection_id: 'local',
  id,
  last_active: 10,
  message_count: 1,
  profile,
  title: id
})

beforeEach(() => {
  $shellChoice.set(true)
  $connection.set({ connectionId: 'local', mode: 'local', profile: 'default' } as never)
  listAllProfileSessions.mockResolvedValue({ sessions: [session('chat-a'), session('chat-b')] })
  getSessionMessages.mockImplementation(async (id: string) => ({
    messages: [
      { content: `MEDIA:/${id.slice(-1)}/notes.md`, role: 'assistant', timestamp: 2000 },
      ...(id === 'chat-b' ? [{ content: 'MEDIA:/b/gone.csv', role: 'assistant', timestamp: 1000 }] : [])
    ],
    session_id: id
  }))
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
  _resetItemIndexForTests()
})

async function selectAll(count: number) {
  render(
    <MemoryRouter initialEntries={['/?tab=file']}>
      <LibraryPage />
    </MemoryRouter>
  )
  await waitFor(() => expect(screen.getAllByRole('checkbox')).toHaveLength(count))
  const boxes = screen.getAllByRole('checkbox')
  fireEvent.click(boxes[0]!)
  fireEvent.click(boxes.at(-1)!, { shiftKey: true })
  // The Library's history foot is a status too; this text names the selection's own.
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

it('refuses files of two profiles before reading either', async () => {
  listAllProfileSessions.mockResolvedValue({ sessions: [session('chat-a'), session('chat-b', 'work')] })
  await selectAll(3)
  api.mockClear()
  fireEvent.click(screen.getByRole('button', { name: 'Ask in new chat' }))

  await waitFor(() => expect($notifications.get()).toHaveLength(1))
  expect($notifications.get()[0]?.message).toContain('different machines or profiles')
  expect(api).not.toHaveBeenCalled()
})
