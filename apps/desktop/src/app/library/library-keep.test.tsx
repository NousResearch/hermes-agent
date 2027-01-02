import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { chatKey, type IndexedChat } from '@/app/artifacts/item-index-snapshot'
import { announceAgentChange } from '@/store/agent-change'
import { $itemIndex, _resetItemIndexForTests } from '@/store/item-index'
import {
  $libraryKeep,
  _resetLibraryKeepForTests,
  DEFAULT_SAVED_BROWSE,
  keepKey,
  setListed,
  updateLibraryKeep
} from '@/store/library-keep'
import { $notifications, clearNotifications } from '@/store/notifications'
import { $shellChoice } from '@/store/shell-variant'

import { $widthClass } from '../redesign/breakpoints'

import { LibraryPage } from './library-page'

// Radix Select scrolls its highlighted option into view; jsdom has no layout.
Element.prototype.scrollIntoView ??= () => undefined

const chat = (sessionId: string, files: string[]): IndexedChat => ({
  connectionId: 'local',
  items: files.map((value, index) => ({
    href: value,
    id: `${sessionId}:${value}`,
    kind: 'file',
    label: value.split('/').pop()!,
    profile: 'default',
    sessionId,
    sessionTitle: sessionId,
    timestamp: 1000 + index,
    value
  })),
  key: chatKey('local', 'default', sessionId),
  lastActive: 1000,
  marker: '1:1',
  profile: 'default',
  sessionId,
  title: sessionId,
  updatedAt: 1000
})

/** The page paints from a stored index checked just now, so nothing is fetched. */
function storeIndex(...chats: IndexedChat[]) {
  _resetItemIndexForTests()
  $itemIndex.set({
    local: {
      error: null,
      failures: [],
      listed: chats.length,
      refreshing: false,
      snapshot: {
        chats: Object.fromEntries(chats.map(entry => [entry.key, entry])),
        checkedAt: Date.now(),
        removed: {}
      }
    }
  })
}

const mount = () =>
  render(
    <MemoryRouter initialEntries={['/?tab=file']}>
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
  _resetItemIndexForTests()
  _resetLibraryKeepForTests()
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

it('reads an empty kind tab as an empty kind, not as items hidden by its list', async () => {
  render(
    <MemoryRouter initialEntries={['/?tab=image']}>
      <LibraryPage />
    </MemoryRouter>
  )

  // Files are in the Library, images are not: no image is hidden, there are simply none.
  expect(await screen.findByText('Nothing here yet')).toBeTruthy()
  expect(screen.queryByText('Everything is hidden')).toBeNull()

  // The same goes for a Saved list: nothing of this kind in it is not "No favorites yet".
  await pickSaved('menuitemradio', /^Favorites/)

  expect(screen.getByText('Nothing here yet')).toBeTruthy()
  expect(screen.queryByText('No favorites yet')).toBeNull()
})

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
  await waitFor(() => expect(window.document.activeElement).toBe(screen.getByLabelText('Search files')))
  expect(screen.getByRole('tab', { name: /Files,\s*1/ })).toBeTruthy()

  act(() => $notifications.get()[0].action!.onClick())
  expect(file('brief.txt')).toBeTruthy()
})

it('lists an opened link under Recently opened', async () => {
  const guide = chat('Guide', ['https://example.com/guide'])
  storeIndex({ ...guide, items: guide.items.map(item => ({ ...item, kind: 'link' as const })) })
  vi.stubGlobal('open', vi.fn())
  render(
    <MemoryRouter initialEntries={['/?tab=link']}>
      <LibraryPage />
    </MemoryRouter>
  )

  await pickSaved('menuitemradio', /^Recently opened/)
  // This empty kind tab reads as the empty kind, not as a list that hid its items.
  expect(screen.getByText('Nothing here yet')).toBeTruthy()
  fireEvent.click(screen.getByRole('button', { name: /All items/ }))

  fireEvent.click(window.document.querySelector('a.library-row-open')!)
  await pickSaved('menuitemradio', /^Recently opened/)
  expect(window.document.querySelector('a.library-row-open')?.getAttribute('href')).toBe('https://example.com/guide')
  vi.unstubAllGlobals()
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
  kind: 'file' as const,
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
  kind: 'file' as const,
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
})

it('remembers each item stepped through in the preview', async () => {
  mount()
  fireEvent.click(file('notes.txt')!)
  fireEvent.keyDown(await screen.findByRole('heading', { name: 'notes.txt' }), { key: 'ArrowRight' })

  await waitFor(() => expect(Object.keys($libraryKeep.get().local.recent)).toHaveLength(2))
})

const sharedChat = (connectionId: string, file: string): IndexedChat => ({
  connectionId,
  items: [
    {
      href: file,
      id: `shared:${file}`,
      kind: 'file',
      label: file.split('/').pop()!,
      profile: 'design',
      sessionId: 'shared',
      sessionTitle: `Shared ${connectionId}`,
      timestamp: 1000,
      value: file
    }
  ],
  key: chatKey(connectionId, 'design', 'shared'),
  lastActive: 1000,
  marker: '1:1',
  profile: 'design',
  sessionId: 'shared',
  title: `Shared ${connectionId}`,
  updatedAt: 1000
})

it('saves an item under the machine whose chat listed it, not a same-id twin', async () => {
  const mine = sharedChat('studio', '/out/a.txt')
  const twin = sharedChat('laptop', '/out/b.txt')
  storeIndex(mine, twin)
  mount()

  await itemMenu('a.txt')
  fireEvent.click(await screen.findByRole('menuitem', { name: 'Add to favorites' }))

  const favorites = $libraryKeep.get().local.favorites
  expect(keepKey('studio', mine.items[0]!) in favorites).toBe(true)
  expect(keepKey('laptop', mine.items[0]!) in favorites).toBe(false)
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

it('remembers a link opened from a grid card', async () => {
  const guide = chat('Guide', ['https://example.com/guide'])
  storeIndex({ ...guide, items: guide.items.map(item => ({ ...item, kind: 'link' as const })) })
  vi.stubGlobal('open', vi.fn())
  render(
    <MemoryRouter initialEntries={['/?tab=link']}>
      <LibraryPage />
    </MemoryRouter>
  )

  fireEvent.click(screen.getByRole('button', { name: 'Grid' }))
  fireEvent.click(await screen.findByRole('link', { name: /guide/i }))

  await waitFor(() => expect(Object.keys($libraryKeep.get().local.recent)).toHaveLength(1))
  vi.unstubAllGlobals()
})

it('remembers a link opened from a compact row menu', async () => {
  const guide = chat('Guide', ['https://example.com/guide'])
  storeIndex({ ...guide, items: guide.items.map(item => ({ ...item, kind: 'link' as const })) })
  $widthClass.set('compact')
  vi.stubGlobal('open', vi.fn())
  render(
    <MemoryRouter initialEntries={['/?tab=link']}>
      <LibraryPage />
    </MemoryRouter>
  )

  fireEvent.keyDown(screen.getByRole('button', { name: /^Actions for/ }), { key: 'Enter' })
  fireEvent.click(await screen.findByRole('menuitem', { name: 'Open link' }))

  await waitFor(() => expect(Object.keys($libraryKeep.get().local.recent)).toHaveLength(1))
  vi.unstubAllGlobals()
})

it('offers Organize on grid cards too', async () => {
  mount()
  fireEvent.click(screen.getByRole('button', { name: 'Grid' }))

  expect((await screen.findAllByRole('button', { name: 'Organize' })).length).toBeGreaterThan(0)
})

it('names a saved search by the browse filters it holds', async () => {
  updateLibraryKeep('local', keep => ({
    ...keep,
    searches: [
      { browse: { ...DEFAULT_SAVED_BROWSE, days: '7' }, id: 'days', query: 'guide', tab: 'file', view: 'all' },
      { browse: { ...DEFAULT_SAVED_BROWSE, profile: 'design' }, id: 'agent', query: 'guide', tab: 'file', view: 'all' }
    ]
  }))
  mount()

  await openMenu(screen.getByRole('button', { name: 'Saved' }))
  expect((await screen.findAllByRole('menuitemcheckbox')).map(row => row.textContent)).toEqual([
    '“guide” · Files · Past 7 days',
    '“guide” · Files · design'
  ])
})

it('a saved search brings back the browse filters it was saved with', async () => {
  mount()
  fireEvent.click(screen.getByRole('button', { name: 'Filters' }))
  fireEvent.click(screen.getByRole('combobox', { name: 'Any date' }))
  fireEvent.click(await screen.findByRole('option', { name: 'Past 7 days' }))
  fireEvent.change(screen.getByLabelText('Search files'), { target: { value: 'brief' } })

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
  fireEvent.change(screen.getByLabelText('Search files'), { target: { value: 'brief' } })
  await pickSaved('menuitem', /^Save this search/)

  cleanup()
  storeIndex(chat('Moodboard', ['/out/brief.txt', '/out/notes.txt']), chat('Later', ['/out/brief-2.txt']))
  mount()
  await pickSaved('menuitemcheckbox', /brief/)

  await waitFor(() => expect(file('notes.txt')).toBeNull())
  expect(file('brief.txt')).toBeTruthy()
  expect(file('brief-2.txt')).toBeTruthy()
  expect(Object.values($libraryKeep.get().local.searches)).toHaveLength(1)
})
