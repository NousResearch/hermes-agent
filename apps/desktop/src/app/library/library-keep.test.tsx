import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { announceAgentChange } from '@/store/agent-change'
import { _resetLibraryItemsForTests, chatKey, type IndexedChat } from '@/store/library-items'
import {
  $libraryKeep,
  _resetLibraryKeepForTests,
  DEFAULT_SAVED_BROWSE,
  keepKey,
  setListed,
  updateLibraryKeep
} from '@/store/library-keep'
import { $notifications, clearNotifications } from '@/store/notifications'
import { $connection } from '@/store/session'
import { $shellChoice } from '@/store/shell-variant'

import { $widthClass } from '../redesign/breakpoints'

import { libraryRow } from './library-items.test-util'
import { LibraryPage } from './library-page'

const getLibraryItems = vi.hoisted(() => vi.fn())

vi.mock('@/api/library-items', () => ({ getLibraryItems }))

// Radix Select scrolls its highlighted option into view; jsdom has no layout.
Element.prototype.scrollIntoView ??= () => undefined

const chat = (sessionId: string, files: string[]): IndexedChat => ({
  connectionId: 'local',
  items: files.map((value, index) => ({
    href: value,
    id: `${sessionId}:${value}`,
    kind: libraryRow(value).kind,
    label: value.split('/').pop()!,
    messageId: 1,
    profile: 'default',
    sessionId,
    sessionTitle: sessionId,
    timestamp: 1000 + index,
    value
  })),
  key: chatKey('local', 'default', sessionId),
  lastActive: 1000,
  profile: 'default',
  sessionId,
  title: sessionId
})

/** The page paints from the list kept from the last visit, and the gateway answers the same list. */
function storeIndex(...chats: IndexedChat[]) {
  const rows = chats.flatMap(entry =>
    entry.items.map(item =>
      libraryRow(item.value, {
        kind: item.kind,
        profile: entry.profile,
        session_id: entry.sessionId,
        session_title: entry.title,
        timestamp: item.timestamp
      })
    )
  )

  _resetLibraryItemsForTests()
  getLibraryItems.mockResolvedValue({ items: rows })
  window.localStorage.setItem(
    'hermes.desktop.libraryItems.v1',
    JSON.stringify({ checkedAt: Date.now(), owner: 'local', rows })
  )
}

const mount = () =>
  render(
    <MemoryRouter initialEntries={['/?tab=document']}>
      <LibraryPage />
    </MemoryRouter>
  )

beforeEach(() => {
  $shellChoice.set(true)
  storeIndex(chat('Moodboard', ['/out/brief.txt', '/out/notes.txt']))
})

afterEach(() => {
  cleanup()
  $shellChoice.set(null)
  $widthClass.set('wide')
  clearNotifications()
  window.localStorage.clear()
  _resetLibraryItemsForTests()
  _resetLibraryKeepForTests()
  $connection.set(null)
  vi.clearAllMocks()
})

const file = (name: string) => screen.queryByRole('button', { name })

async function openMenu(trigger: HTMLElement) {
  fireEvent.keyDown(trigger, { key: 'Enter' })

  return screen.findByRole('menu')
}

const itemMenu = (name: string) =>
  openMenu(within(file(name)!.closest('tr')!).getByRole('button', { name: 'Organize' }))

async function pickSaved(role: 'menuitem' | 'menuitemcheckbox' | 'menuitemradio', name: RegExp) {
  await openMenu(screen.getByRole('button', { name: 'Saved' }))
  fireEvent.click(await screen.findByRole(role, { name }))
  await waitFor(() => expect(screen.queryByRole('menu')).toBeNull())
}

it('says everything is hidden when the shown kind does have items', async () => {
  for (const item of chat('Moodboard', ['/out/brief.txt', '/out/notes.txt']).items) {
    updateLibraryKeep('local', setListed('hidden', 'local', item, true))
  }

  mount()

  expect(await screen.findByText('Everything is hidden')).toBeTruthy()
})

it('keeps a favorite listed after its chat left the recent chats', async () => {
  mount()
  await itemMenu('brief.txt')
  fireEvent.click(await screen.findByRole('menuitem', { name: 'Add to favorites' }))
  // The menu gives the focus back to its own button while the row stays.
  await waitFor(() => expect(window.document.activeElement?.getAttribute('aria-label')).toBe('Organize'))

  cleanup()
  _resetLibraryKeepForTests()
  storeIndex(chat('Newer', ['/out/newer.txt']))
  mount()
  expect(file('brief.txt')).toBeNull()

  await pickSaved('menuitemradio', /^Favorites/)
  expect(file('brief.txt')).toBeTruthy()
  expect(file('newer.txt')).toBeNull()
})

it('hides an item from the list and its counts, and Undo brings it back', async () => {
  mount()
  await itemMenu('brief.txt')
  fireEvent.click(await screen.findByRole('menuitem', { name: 'Hide from Library' }))

  await waitFor(() => expect(file('brief.txt')).toBeNull())
  await waitFor(() => expect(window.document.activeElement).toBe(screen.getByLabelText('Search documents')))
  expect(screen.getByRole('tab', { name: /Documents,\s*1/ })).toBeTruthy()

  act(() => $notifications.get()[0].action!.onClick())
  expect(file('brief.txt')).toBeTruthy()
})

it('makes a collection from an item and shows only what is in it', async () => {
  mount()
  await itemMenu('notes.txt')
  fireEvent.keyDown(await screen.findByRole('menuitem', { name: 'Collections' }), { key: 'ArrowRight' })
  fireEvent.click(await screen.findByRole('menuitem', { name: 'New collection…' }))

  const dialog = await screen.findByRole('dialog', { name: 'New collection' })
  fireEvent.change(within(dialog).getByRole('textbox', { name: 'Name' }), { target: { value: 'Launch' } })
  fireEvent.click(within(dialog).getByRole('button', { name: 'Save' }))
  await waitFor(() => expect(screen.queryByRole('dialog')).toBeNull())

  await pickSaved('menuitemradio', /^Launch/)
  expect(file('notes.txt')).toBeTruthy()
  expect(file('brief.txt')).toBeNull()

  // Deleting it shows everything again; its Undo stays on the page and brings back what was in it.
  fireEvent.click(screen.getByRole('button', { name: 'Delete' }))
  expect(file('brief.txt')).toBeTruthy()
  // Its agent is renamed while the Undo waits: what comes back names the agent as it is now.
  act(() => announceAgentChange('local', 'default', 'studio'))
  fireEvent.click(screen.getByRole('button', { name: 'Undo' }))
  expect(screen.getByRole('heading', { name: 'Launch' })).toBeTruthy()
  expect(file('notes.txt')).toBeTruthy()
  expect(file('brief.txt')).toBeNull()
  expect(Object.values($libraryKeep.get().local.records).map(record => record.item.profile)).toEqual(['studio'])
})

const oldSaved = {
  href: '/out/old.txt',
  id: 'gone:/out/old.txt',
  kind: 'document' as const,
  label: 'old.txt',
  profile: 'default',
  sessionId: 'gone',
  sessionTitle: 'Old chat',
  timestamp: 900,
  value: '/out/old.txt'
}

const briefSaved = {
  href: '/out/brief.txt',
  id: 'Moodboard:/out/brief.txt',
  kind: 'document' as const,
  label: 'brief.txt',
  profile: 'default',
  sessionId: 'Moodboard',
  sessionTitle: 'Moodboard',
  timestamp: 1000,
  value: '/out/brief.txt'
}

it('keeps the saved list rules under a source filter', async () => {
  updateLibraryKeep('local', setListed('favorites', 'local', briefSaved, true))
  updateLibraryKeep('local', setListed('favorites', 'local', oldSaved, true))
  mount()
  await pickSaved('menuitemradio', /^Favorites/)

  expect(file('brief.txt')).toBeTruthy()
  expect(file('old.txt')).toBeTruthy()
  expect(file('notes.txt')).toBeNull()

  fireEvent.click(screen.getByRole('button', { name: /^Filters/ }))
  fireEvent.click(screen.getByRole('combobox', { name: 'All chats' }))
  fireEvent.click(await screen.findByRole('option', { name: 'Moodboard' }))

  // Another file of the same chat is not a favorite, and must not come back with the chat filter.
  expect(file('brief.txt')).toBeTruthy()
  expect(file('notes.txt')).toBeNull()

  fireEvent.click(screen.getByRole('combobox', { name: 'All chats' }))
  fireEvent.click(await screen.findByRole('option', { name: 'Old chat' }))

  expect(file('old.txt')).toBeTruthy()
  expect(file('brief.txt')).toBeNull()
})

it('keeps an older saved item previewable when its chat left the index', async () => {
  updateLibraryKeep('local', setListed('favorites', 'local', oldSaved, true));
  mount()
  await pickSaved('menuitemradio', /^Favorites/)
  fireEvent.click(file('old.txt')!)

  expect(await screen.findByRole('heading', { name: 'old.txt' })).toBeTruthy()
  await waitFor(() => expect(screen.getByRole('heading', { name: 'old.txt' })).toBeTruthy())

  // An earlier Library called every file that is not a picture `file`. Its saved PDF is a document,
  // under the key it was saved with.
  cleanup()
  _resetLibraryKeepForTests()

  const pdf = {
    ...oldSaved,
    href: '/out/old.pdf',
    id: 'gone:/out/old.pdf',
    kind: 'file',
    label: 'old.pdf',
    messageId: 7,
    value: '/out/old.pdf'
  }
  const key = keepKey('local', pdf as unknown as typeof oldSaved)

  window.localStorage.setItem(
    'hermes:library-keep:v1:local',
    JSON.stringify({ favorites: { [key]: 5 }, records: { [key]: { connectionId: 'local', item: pdf } } })
  )
  mount()
  await pickSaved('menuitemradio', /^Favorites/)

  expect(file('old.pdf')).toBeTruthy()
  expect(screen.getByRole('tab', { name: /^Documents/ })).toBeTruthy()
  expect(screen.queryByRole('tab', { name: /^Other/ })).toBeNull()
  expect(Object.keys($libraryKeep.get().local.favorites)).toEqual([key])
  expect($libraryKeep.get().local.records[key]!.item).toMatchObject({ kind: 'document', messageId: 7 })
})

it('remembers each item stepped through in the preview', async () => {
  mount()
  fireEvent.click(file('notes.txt')!)
  fireEvent.keyDown(await screen.findByRole('heading', { name: 'notes.txt' }), { key: 'ArrowRight' })

  await waitFor(() => expect(Object.keys($libraryKeep.get().local.recent)).toHaveLength(2))
})

it('saves an item under the machine whose chat listed it', async () => {
  $connection.set({ connectionId: 'studio', mode: 'remote' } as never)
  getLibraryItems.mockResolvedValue({ items: [libraryRow('/out/a.txt', { profile: 'design', session_id: 'shared' })] })
  mount()
  await screen.findByRole('button', { name: 'a.txt' })

  await itemMenu('a.txt')
  fireEvent.click(await screen.findByRole('menuitem', { name: 'Add to favorites' }))

  const item = { profile: 'design', sessionId: 'shared', value: '/out/a.txt' }
  const favorites = Object.assign({}, ...Object.values($libraryKeep.get()).map(keep => keep.favorites))
  expect(Object.keys(favorites)).toEqual([keepKey('studio', item as never)])
})

it('never brings a hidden item back with an All items source filter', async () => {
  mount()
  await itemMenu('brief.txt')
  fireEvent.click(await screen.findByRole('menuitem', { name: 'Hide from Library' }))
  await waitFor(() => expect(file('brief.txt')).toBeNull())

  fireEvent.click(screen.getByRole('button', { name: /^Filters/ }))
  fireEvent.click(screen.getByRole('combobox', { name: 'All chats' }))
  fireEvent.click(await screen.findByRole('option', { name: 'Moodboard' }))

  expect(file('notes.txt')).toBeTruthy()
  expect(file('brief.txt')).toBeNull()
})

it('offers Organize on cards too', async () => {
  storeIndex(chat('Moodboard', ['/out/cover.png']))
  render(
    <MemoryRouter initialEntries={['/?tab=media']}>
      <LibraryPage />
    </MemoryRouter>
  )

  expect((await screen.findAllByRole('button', { name: 'Organize' })).length).toBeGreaterThan(0)
})

it('names a saved search by the browse filters it holds', async () => {
  updateLibraryKeep('local', keep => ({
    ...keep,
    searches: [
      { browse: { ...DEFAULT_SAVED_BROWSE, days: '7' }, id: 'days', query: 'guide', tab: 'document', view: 'all' },
      {
        browse: { ...DEFAULT_SAVED_BROWSE, profile: 'design' },
        id: 'agent',
        query: 'guide',
        tab: 'document',
        view: 'all'
      }
    ]
  }))
  mount()

  await openMenu(screen.getByRole('button', { name: 'Saved' }))
  expect((await screen.findAllByRole('menuitemcheckbox')).map(row => row.textContent)).toEqual([
    '“guide” · Documents · Past 7 days',
    '“guide” · Documents · design'
  ])
})

it('a saved search brings back the browse filters it was saved with', async () => {
  mount()
  fireEvent.click(screen.getByRole('button', { name: 'Filters' }))
  fireEvent.click(screen.getByRole('combobox', { name: 'Any date' }))
  fireEvent.click(await screen.findByRole('option', { name: 'Past 7 days' }))
  fireEvent.change(screen.getByLabelText('Search documents'), { target: { value: 'brief' } })

  await pickSaved('menuitem', /^Save this search/)
  expect(within(screen.getByRole('combobox', { name: 'Any date' })).getByText('Past 7 days')).toBeTruthy()

  // Another date, then the saved search puts the saved one back.
  fireEvent.click(screen.getByRole('combobox', { name: 'Any date' }))
  fireEvent.click(await screen.findByRole('option', { name: 'Past 24 hours' }))
  await pickSaved('menuitemcheckbox', /brief/)

  expect(within(screen.getByRole('combobox', { name: 'Any date' })).getByText('Past 7 days')).toBeTruthy()
})

it('runs a saved search over what the Library holds now', async () => {
  mount()
  fireEvent.change(screen.getByLabelText('Search documents'), { target: { value: 'brief' } })
  await pickSaved('menuitem', /^Save this search/)

  cleanup()
  storeIndex(chat('Moodboard', ['/out/brief.txt', '/out/notes.txt']), chat('Later', ['/out/brief-2.txt']))
  mount()
  await pickSaved('menuitemcheckbox', /brief/)

  await waitFor(() => expect(file('notes.txt')).toBeNull())
  expect(file('brief.txt')).toBeTruthy()
  expect(file('brief-2.txt')).toBeTruthy()
  expect(Object.values($libraryKeep.get().local.searches)).toHaveLength(1)

  // No document is left, only a picture with the same word. The search is still of documents: it
  // finds nothing, is still the one ticked, and can be removed.
  cleanup()
  storeIndex(chat('Moodboard', ['/out/brief.png']))
  mount()
  await pickSaved('menuitemcheckbox', /brief/)

  expect(await screen.findByText('No matches')).toBeTruthy()
  expect(screen.queryByRole('button', { name: /brief\.png/ })).toBeNull()
  await pickSaved('menuitem', /^Remove this saved search/)
  expect($libraryKeep.get().local.searches).toEqual([])
})

it('a search saved on the Files tab of an earlier Library still leaves pictures out', async () => {
  storeIndex(chat('Moodboard', ['/out/brief.txt', '/out/brief.png', '/out/brief.mp4']))
  window.localStorage.setItem(
    'hermes:library-keep:v1:local',
    JSON.stringify({ searches: [{ browse: DEFAULT_SAVED_BROWSE, id: 'old', query: 'brief', tab: 'file', view: 'all' }] })
  )
  mount()
  await pickSaved('menuitemcheckbox', /brief/)

  // The text file and the video, and not the picture beside them.
  await waitFor(() => expect(screen.getByRole('button', { name: /brief\.mp4/ })).toBeTruthy())
  expect(screen.getAllByRole('tab').map(tab => tab.textContent)).toEqual(['All2', 'Images and videos1', 'Documents1'])
})
