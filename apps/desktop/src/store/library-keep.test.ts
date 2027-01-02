// @vitest-environment jsdom
import { afterEach, expect, it } from 'vitest'

import type { ArtifactRecord } from '@/app/artifacts/artifact-utils'

import { announceAgentChange } from './agent-change'
import { $libraryItems, _resetLibraryItemsForTests, chatKey, type IndexedChat } from './library-items'
import {
  $libraryKeep,
  _resetLibraryKeepForTests,
  addCollection,
  addRecent,
  currentKeepKey,
  decodeLibraryKeep,
  DEFAULT_SAVED_BROWSE,
  EMPTY_LIBRARY_KEEP,
  forgetDeletedChat,
  forgetLibraryKeep,
  itemsInView,
  keepKey,
  loadLibraryKeep,
  MAX_RECENT_ITEMS,
  removeCollection,
  restoreCollection,
  sameSearch,
  setInCollection,
  setListed,
  updateLibraryKeep
} from './library-keep'

const KEY = 'hermes:library-keep:v1:studio'

const record = (value: string, extra: Partial<ArtifactRecord> = {}): ArtifactRecord => ({
  href: value,
  id: `chat:${value}`,
  kind: 'file',
  label: value.split('/').pop() ?? value,
  profile: 'design',
  sessionId: 'chat',
  sessionTitle: 'Moodboard',
  timestamp: 1000,
  value,
  ...extra
})

const NOTHING_INDEXED = { chats: {}, items: [], keys: new Map<string, string>() }

afterEach(() => {
  window.localStorage.clear()
  _resetLibraryItemsForTests()
  _resetLibraryKeepForTests()
})

it('names the same path on another machine or profile as another item', () => {
  const brief = record('/out/brief.md')

  updateLibraryKeep('studio', setListed('hidden', 'studio', brief, true))
  const { hidden } = $libraryKeep.get().studio

  expect(keepKey('studio', record('/out//brief.md', { sessionId: 'later' })) in hidden).toBe(true)
  expect(keepKey('laptop', brief) in hidden).toBe(false)
  expect(keepKey('studio', record('/out/brief.md', { profile: 'work' })) in hidden).toBe(false)
})

it('shows a kept item after its chat left the index and the app restarted, routed to its own machine', () => {
  updateLibraryKeep('studio', setListed('favorites', 'studio', record('/out/brief.md'), true))
  _resetLibraryKeepForTests()
  loadLibraryKeep('studio')

  const { chats, items } = itemsInView($libraryKeep.get().studio, 'favorites', NOTHING_INDEXED)

  expect(items.map(item => item.value)).toEqual(['/out/brief.md'])
  expect(Object.values(chats)).toMatchObject([{ connectionId: 'studio', profile: 'design', sessionId: 'chat' }])
})

it('never stores an inline image, and says it cannot be shown once its chat is gone', () => {
  const inline = record(`data:image/png;base64,${'A'.repeat(5000)}`, { kind: 'image' })

  updateLibraryKeep('studio', setListed('favorites', 'studio', inline, true))
  const keep = $libraryKeep.get().studio

  expect(window.localStorage.getItem(KEY)).not.toContain('AAAA')
  expect(itemsInView(keep, 'favorites', NOTHING_INDEXED)).toMatchObject({ items: [], missing: 1 })
  expect(
    itemsInView(keep, 'favorites', {
      chats: {},
      items: [inline],
      keys: new Map([[inline.id, keepKey('studio', inline)]])
    }).items
  ).toEqual([inline])
})

it('adds to what another window stored instead of overwriting it', () => {
  loadLibraryKeep('studio')

  const theirs = setListed('favorites', 'studio', record('/out/theirs.md'), true)(EMPTY_LIBRARY_KEEP)
  window.localStorage.setItem(KEY, JSON.stringify(theirs))
  updateLibraryKeep('studio', setListed('favorites', 'studio', record('/out/ours.md'), true))

  const stored = decodeLibraryKeep(window.localStorage.getItem(KEY))
  expect(
    Object.values(stored.records)
      .map(entry => entry.item.label)
      .sort()
  ).toEqual(['ours.md', 'theirs.md'])
})

it('hides an item from every list but Hidden, and showing it again restores its places', () => {
  const brief = record('/out/brief.md')
  const apply = (change: Parameters<typeof updateLibraryKeep>[1]) => updateLibraryKeep('studio', change)
  const shown = (view: 'collection:c' | 'favorites' | 'hidden') =>
    itemsInView($libraryKeep.get().studio, view, NOTHING_INDEXED).items.length

  apply(addCollection({ id: 'c', items: {}, name: 'Launch' }))
  apply(setInCollection('c', 'studio', brief, true))
  apply(setListed('favorites', 'studio', brief, true))
  apply(setListed('hidden', 'studio', brief, true))
  expect([shown('favorites'), shown('collection:c'), shown('hidden')]).toEqual([0, 0, 1])

  apply(setListed('hidden', 'studio', brief, false))
  expect([shown('favorites'), shown('collection:c'), shown('hidden')]).toEqual([1, 1, 0])
})

it('keeps the most recently opened items only, and no record a list no longer names', () => {
  for (let index = 0; index < MAX_RECENT_ITEMS + 5; index++) {
    updateLibraryKeep('studio', addRecent('studio', record(`/out/${index}.md`), index))
  }

  updateLibraryKeep('studio', addRecent('studio', record('/out/20.md'), 1000))

  const keep = $libraryKeep.get().studio
  const { items } = itemsInView(keep, 'recent', NOTHING_INDEXED)

  expect(items).toHaveLength(MAX_RECENT_ITEMS)
  expect(items.slice(0, 2).map(item => item.label)).toEqual(['20.md', '54.md'])
  expect(Object.keys(keep.records)).toHaveLength(MAX_RECENT_ITEMS)
})

it('brings a deleted collection back with its items and searches', () => {
  const apply = (change: Parameters<typeof updateLibraryKeep>[1]) => updateLibraryKeep('studio', change)

  apply(addCollection({ id: 'c', items: {}, name: 'Launch' }))
  apply(setInCollection('c', 'studio', record('/out/brief.md'), true))
  apply(keep => ({
    ...keep,
    searches: [{ browse: DEFAULT_SAVED_BROWSE, id: 's', query: 'brief', tab: 'document', view: 'collection:c' }]
  }))
  const before = $libraryKeep.get().studio

  apply(removeCollection('c'))
  expect($libraryKeep.get().studio).toEqual(EMPTY_LIBRARY_KEEP)

  apply(restoreCollection('c', before))
  expect($libraryKeep.get().studio).toEqual(before)
})

it('keeps a cleanable marker for an inline image too large to store', () => {
  const inline = record(`data:image/png;base64,${'A'.repeat(5000)}`, { kind: 'image' })

  updateLibraryKeep('studio', setListed('favorites', 'studio', inline, true))
  _resetLibraryKeepForTests()
  loadLibraryKeep('studio')

  const key = keepKey('studio', inline)
  const keep = $libraryKeep.get().studio

  expect(key in keep.favorites).toBe(true)
  expect(keep.records[key]).toMatchObject({ connectionId: 'studio', valueOmitted: true })
  expect(window.localStorage.getItem(KEY)).not.toContain('AAAA')
  expect(itemsInView(keep, 'favorites', NOTHING_INDEXED)).toMatchObject({ items: [], missing: 1 })

  forgetDeletedChat(['chat'], (connectionId, profile) => connectionId === 'studio' && profile === 'design')
  expect(key in keeper('studio').favorites).toBe(false)
  expect(keeper('studio').records[key]).toBeUndefined()
})

/** The lists this window holds for an owner. */
const keeper = (owner: string) => $libraryKeep.get()[owner]

it('an Undo holding lists from before an agent rename cannot bring a deleted chat back', () => {
  const apply = (change: Parameters<typeof updateLibraryKeep>[1]) => updateLibraryKeep('studio', change)

  apply(addCollection({ id: 'c', items: {}, name: 'Launch' }))
  apply(setInCollection('c', 'studio', record('/out/brief.md'), true))
  const before = $libraryKeep.get().studio

  apply(removeCollection('c'))
  // The chat is deleted, then its agent is renamed while the collection's Undo still waits.
  forgetDeletedChat(['chat'], (connectionId, profile) => connectionId === 'studio' && profile === 'design')
  announceAgentChange('studio', 'design', 'writer')

  apply(restoreCollection('c', before))

  expect(keeper('studio').collections[0]?.items).toEqual({})
  expect(keeper('studio').records).toEqual({})
  expect(decodeLibraryKeep(window.localStorage.getItem(KEY)).records).toEqual({})
})

it('removing a connection leaves nothing kept about it in any connection lists', () => {
  const mine = record('/out/mine.md')
  const theirs = record('/out/theirs.md')

  updateLibraryKeep('local', setListed('favorites', 'local', mine, true))
  updateLibraryKeep('local', setListed('favorites', 'studio', theirs, true))
  updateLibraryKeep('studio', setListed('favorites', 'studio', theirs, true))

  forgetLibraryKeep('studio')

  expect(keepKey('studio', theirs) in keeper('local').favorites).toBe(false)
  expect(keepKey('studio', theirs) in keeper('local').records).toBe(false)
  expect(keepKey('local', mine) in keeper('local').favorites).toBe(true)
  expect(window.localStorage.getItem('hermes:library-keep:v1:studio')).toBeNull()
})

it('keeps only a marker when another chat keeps a deleted chat’s huge inline image', () => {
  const value = `data:image/png;base64,${'A'.repeat(5000)}`
  const gone = { ...record(value, { kind: 'image' }), sessionId: 'gone' }
  const alive = { ...record(value, { kind: 'image' }), sessionId: 'alive' }
  const other: IndexedChat = {
    connectionId: 'studio',
    items: [alive],
    key: chatKey('studio', 'design', 'alive'),
    lastActive: 1000,
    profile: 'design',
    sessionId: 'alive',
    title: 'Still here'
  }

  $libraryItems.set({
    studio: {
      chats: { [other.key]: other },
      checkedAt: 1000,
      error: null,
      items: [alive],
      outdated: false,
      refreshing: false,
      unread: [],
      waiting: null
    }
  })
  updateLibraryKeep('studio', setListed('favorites', 'studio', gone, true))

  forgetDeletedChat(['gone'], (connectionId, profile) => connectionId === 'studio' && profile === 'design')

  const keep = $libraryKeep.get().studio
  const key = keepKey('studio', gone)

  expect(key in keep.favorites).toBe(true)
  expect(keep.records[key]).toMatchObject({ valueOmitted: true })
  expect(JSON.stringify(decodeLibraryKeep(window.localStorage.getItem(KEY)))).not.toContain('AAAA')
  expect(JSON.stringify(keep)).not.toContain('AAAA')
  expect(itemsInView(keep, 'favorites', NOTHING_INDEXED)).toMatchObject({ items: [], missing: 1 })
})

it('a saved search remembers its browse filters, and older ones read the default browse', () => {
  const browse = { ...DEFAULT_SAVED_BROWSE, days: '7', profile: 'design' }

  updateLibraryKeep('studio', keep => ({
    ...keep,
    searches: [{ browse, id: 's', query: 'brief', tab: 'document', view: 'all' }]
  }))
  _resetLibraryKeepForTests()
  loadLibraryKeep('studio')

  expect($libraryKeep.get().studio.searches[0].browse).toEqual(browse)
  expect(
    sameSearch($libraryKeep.get().studio.searches[0], { browse, query: 'brief', tab: 'document', view: 'all' })
  ).toBe(true)
  expect(
    sameSearch($libraryKeep.get().studio.searches[0], {
      browse: { ...browse, days: '' },
      query: 'brief',
      tab: 'document',
      view: 'all'
    })
  ).toBe(false)

  window.localStorage.setItem(
    KEY,
    JSON.stringify({
      searches: [
        { id: 'old', query: 'x', tab: 'image', view: 'all' },
        { id: 'links', query: 'y', tab: 'link', view: 'all' }
      ]
    })
  )
  _resetLibraryKeepForTests()
  loadLibraryKeep('studio')

  // An older search reads the default browse and the tab its kind has now; one over links, which the
  // Library no longer lists, is dropped.
  expect($libraryKeep.get().studio.searches).toEqual([
    { browse: DEFAULT_SAVED_BROWSE, id: 'old', query: 'x', tab: 'media', view: 'all' }
  ])
})

it('lists an older saved file in its rebuilt chat, so a text hit inside it survives', () => {
  const brief = record('/out/brief.md')

  updateLibraryKeep('studio', setListed('favorites', 'studio', brief, true))

  const shown = itemsInView($libraryKeep.get().studio, 'favorites', NOTHING_INDEXED)
  const rebuilt = Object.values(shown.chats).find(chat => chat.sessionId === 'chat')

  expect(rebuilt?.items.map(item => item.value)).toEqual(['/out/brief.md'])
})

it('counts hidden kept items in the All kind so a filtered list can say everything is hidden', () => {
  const brief = record('/out/brief.md')

  updateLibraryKeep('studio', setListed('favorites', 'studio', brief, true))
  updateLibraryKeep('studio', setListed('hidden', 'studio', brief, true))

  const shown = itemsInView($libraryKeep.get().studio, 'favorites', NOTHING_INDEXED)

  expect(shown.items).toHaveLength(0)
  expect(shown.kinds.all).toBe(1)
})

it('keeps a filter-only saved search after a reload', () => {
  const browse = { ...DEFAULT_SAVED_BROWSE, days: '7' }

  window.localStorage.setItem(
    KEY,
    JSON.stringify({ searches: [{ browse, id: 's', query: '', tab: 'document', view: 'favorites' }] })
  )
  _resetLibraryKeepForTests()
  loadLibraryKeep('studio')

  expect($libraryKeep.get().studio.searches).toMatchObject([{ browse, id: 's', query: '' }])
})

it('renames a saved search agent and chat filters with the agent', () => {
  const chat = chatKey('studio', 'design', 'session-1')

  updateLibraryKeep('studio', keep => ({
    ...keep,
    searches: [
      {
        browse: { ...DEFAULT_SAVED_BROWSE, chat, connection: 'studio', profile: 'design' },
        id: 's',
        query: 'brief',
        tab: 'document',
        view: 'all'
      },
      {
        browse: { ...DEFAULT_SAVED_BROWSE, connection: 'local', profile: 'design' },
        id: 'other',
        query: 'brief',
        tab: 'document',
        view: 'all'
      }
    ]
  }))
  announceAgentChange('studio', 'design', 'writer')

  expect($libraryKeep.get().studio.searches[0].browse).toEqual({
    ...DEFAULT_SAVED_BROWSE,
    chat: chatKey('studio', 'writer', 'session-1'),
    connection: 'studio',
    profile: 'writer'
  })
  // Another machine's agent of the same name keeps its own filter.
  expect($libraryKeep.get().studio.searches[1].browse).toEqual({
    ...DEFAULT_SAVED_BROWSE,
    connection: 'local',
    profile: 'design'
  })
})

it('names the current key of a hidden item after an agent rename', () => {
  const item = record('/out/brief.md')
  const before = keepKey('studio', item)

  announceAgentChange('studio', 'design', 'writer')

  expect(currentKeepKey(before)).toBe(keepKey('studio', { ...item, profile: 'writer' }))
})
