/**
 * WHAT THE USER KEEPS IN THE LIBRARY: favorites, collections, saved searches, recently opened and
 * hidden items.
 *
 * - Owner: a connection, as in the item index (`ownerKeyOf`), one localStorage record each. Inside
 *   it an item is named by the connection and profile that own its chat plus its file or link
 *   (`keepKey`), so the same path on another machine or profile is another item.
 * - A kept item outlives the index's recent-chat window: its small record (name, path or address,
 *   chat) is stored beside the lists. The file itself is never copied, changed or removed; hiding
 *   only leaves it out of the lists.
 * - Deleting a chat takes its records with it (`forgetDeletedChat`), once the delete succeeded. An
 *   archived chat, or one that merely left the recent window, keeps them.
 * - Renaming an agent moves its items to the new name; deleting it drops them (`onAgentChange`).
 * - Windows: every change is applied to what storage holds now, then written at once, so two windows
 *   never overwrite each other's changes; a `storage` event adopts the other window's write.
 */
import { atom } from 'nanostores'

import {
  ARTIFACT_FILTERS,
  type ArtifactFilter,
  artifactIdentity,
  type ArtifactRecord
} from '@/app/artifacts/artifact-utils'
import { chatKey, type IndexedChat, MAX_STORED_VALUE_CHARS } from '@/app/artifacts/item-index-snapshot'
import { readKey, writeKey } from '@/lib/storage'

import { type AgentChange, onAgentChange } from './agent-change'
import { peekOwnerIndex } from './item-index'
import { normalizeProfileKey } from './profile'

const KEY_PREFIX = 'hermes:library-keep:v1:'

export const MAX_RECENT_ITEMS = 50

/** Item key → when it was added (ms). */
export type KeepList = Record<string, number>

export interface KeptRecord {
  connectionId: string
  item: ArtifactRecord
}

export interface LibraryCollection {
  id: string
  name: string
  items: KeepList
}

/** Which part of the Library is shown: everything, one of the built-in lists, or a collection. */
export type LibraryView = 'all' | 'favorites' | 'hidden' | 'recent' | `collection:${string}`

export interface SavedSearch {
  id: string
  query: string
  tab: ArtifactFilter
  view: LibraryView
}

export interface LibraryKeep {
  collections: LibraryCollection[]
  favorites: KeepList
  hidden: KeepList
  recent: KeepList
  /** The record of every item a list names (an inline `data:` image too large to store has none). */
  records: Record<string, KeptRecord>
  searches: SavedSearch[]
}

const emptyKeep = (): LibraryKeep => ({
  collections: [],
  favorites: {},
  hidden: {},
  recent: {},
  records: {},
  searches: []
})

export const EMPTY_LIBRARY_KEEP: LibraryKeep = emptyKeep()

/** Every owner this window has opened, by owner key. */
export const $libraryKeep = atom<Record<string, LibraryKeep>>({})

/** A short stable stand-in for an inline image's bytes, so a key never carries them. */
function digest(text: string): string {
  let left = 0x811c9dc5
  let right = 0x1000193

  for (let index = 0; index < text.length; index++) {
    const code = text.charCodeAt(index)
    left = Math.imul(left ^ code, 0x01000193)
    right = Math.imul(right ^ code, 0x5bd1e995)
  }

  return `${text.length}-${(left >>> 0).toString(36)}-${(right >>> 0).toString(36)}`
}

/** The item's name in every list: the connection and profile of its chat, then its file or link. */
export function keepKey(connectionId: string, item: ArtifactRecord): string {
  const identity = artifactIdentity(item.value)

  return chatKey(connectionId, item.profile || 'default', identity.startsWith('data:') ? digest(identity) : identity)
}

// ── Reading what is stored ─────────────────────────────────────────────────

type Raw = Record<string, unknown>

const isRaw = (value: unknown): value is Raw => typeof value === 'object' && value !== null && !Array.isArray(value)
const isText = (value: unknown): value is string => typeof value === 'string' && value.length > 0

function decodeList(raw: unknown): KeepList {
  return isRaw(raw)
    ? Object.fromEntries(Object.entries(raw).filter((entry): entry is [string, number] => Number.isFinite(entry[1])))
    : {}
}

function decodeRecord(raw: unknown): KeptRecord | null {
  if (!isRaw(raw) || !isText(raw.connectionId) || !isRaw(raw.item)) {
    return null
  }

  const { href, id, kind, label, onUserDevice, profile, sessionId, sessionTitle, timestamp, value } = raw.item

  if (![href, id, sessionId, value].every(isText) || kind === 'all' || !Number.isFinite(timestamp)) {
    return null
  }

  if (!ARTIFACT_FILTERS.includes(kind as ArtifactFilter) || typeof label !== 'string') {
    return null
  }

  return {
    connectionId: raw.connectionId,
    item: {
      href,
      id,
      kind,
      label,
      profile: isText(profile) ? profile : 'default',
      sessionId,
      sessionTitle: typeof sessionTitle === 'string' ? sessionTitle : '',
      timestamp,
      value,
      ...(onUserDevice === true ? { onUserDevice: true } : {})
    } as ArtifactRecord
  }
}

function decodeRecords(raw: unknown): Record<string, KeptRecord> {
  const records: Record<string, KeptRecord> = {}

  for (const [key, entry] of Object.entries(isRaw(raw) ? raw : {})) {
    const record = decodeRecord(entry)

    if (record) {
      records[key] = record
    }
  }

  return records
}

const decodeArray = <T>(raw: unknown, decode: (entry: Raw) => null | T): T[] =>
  (Array.isArray(raw) ? raw : [])
    .filter(isRaw)
    .map(decode)
    .filter((entry): entry is T => entry !== null)

/** The stored lists; anything malformed is dropped on its own, and nothing readable means empty. */
export function decodeLibraryKeep(text: null | string): LibraryKeep {
  let raw: unknown

  try {
    raw = JSON.parse(text ?? 'null')
  } catch {
    return emptyKeep()
  }

  if (!isRaw(raw)) {
    return emptyKeep()
  }

  return {
    collections: decodeArray(raw.collections, entry =>
      isText(entry.id) && isText(entry.name) ? { id: entry.id, items: decodeList(entry.items), name: entry.name } : null
    ),
    favorites: decodeList(raw.favorites),
    hidden: decodeList(raw.hidden),
    recent: decodeList(raw.recent),
    records: decodeRecords(raw.records),
    searches: decodeArray(raw.searches, entry =>
      isText(entry.id) && isText(entry.query) && isText(entry.view) && ARTIFACT_FILTERS.includes(entry.tab as never)
        ? { id: entry.id, query: entry.query, tab: entry.tab as ArtifactFilter, view: entry.view as LibraryView }
        : null
    )
  }
}

// ── Changing it ────────────────────────────────────────────────────────────

const storageKey = (owner: string) => `${KEY_PREFIX}${owner}`

let listening = false

function listen(): void {
  if (listening || typeof window === 'undefined') {
    return
  }

  listening = true
  agentChannel = typeof BroadcastChannel === 'undefined' ? null : new BroadcastChannel('hermes:library-agents')
  // The other window already changed storage; only an Undo waiting in this one still needs telling.
  agentChannel?.addEventListener('message', ({ data }: MessageEvent<unknown>) => {
    if (isRaw(data) && isText(data.connectionId) && isText(data.from) && (data.to === null || isText(data.to))) {
      agentChanges.push({ connectionId: data.connectionId, from: data.from, to: data.to })
    }
  })
  window.addEventListener('storage', event => {
    const owner = event.key?.startsWith(KEY_PREFIX) ? event.key.slice(KEY_PREFIX.length) : null

    if (owner !== null && $libraryKeep.get()[owner]) {
      // What is stored now, not the event's copy: queued events may be older than a change made here.
      $libraryKeep.set({ ...$libraryKeep.get(), [owner]: decodeLibraryKeep(readKey(storageKey(owner))) })
    }
  })
}

/** Load the owner's lists into {@link $libraryKeep} (once per window). */
export function loadLibraryKeep(owner: string): void {
  listen()

  if (!$libraryKeep.get()[owner]) {
    $libraryKeep.set({ ...$libraryKeep.get(), [owner]: decodeLibraryKeep(readKey(storageKey(owner))) })
  }
}

const listsOf = (keep: LibraryKeep) => [
  keep.favorites,
  keep.recent,
  keep.hidden,
  ...keep.collections.map(entry => entry.items)
]

/** Drop the records no list names any more. */
function pruneRecords(keep: LibraryKeep): LibraryKeep {
  const lists = listsOf(keep)
  const named = Object.entries(keep.records).filter(([key]) => lists.some(list => key in list))

  return { ...keep, records: Object.fromEntries(named) }
}

/** The chats deleted in this window, so an Undo holding older lists cannot bring their records back. */
const deletedChats: Array<(record: KeptRecord) => boolean> = []

const isDeleted = (record: KeptRecord) => deletedChats.some(matches => matches(record))

/** Take deleted chats out of the lists. A file or link that a chat still in the index also names
 *  stays listed, with that chat's record. */
function dropDeletedChats(owner: string, keep: LibraryKeep): LibraryKeep {
  const doomed = new Set(Object.keys(keep.records).filter(key => isDeleted(keep.records[key])))

  if (!doomed.size) {
    return keep
  }

  const records = Object.fromEntries(Object.entries(keep.records).filter(([key]) => !doomed.has(key)))

  for (const { connectionId, items } of Object.values(peekOwnerIndex(owner).snapshot.chats)) {
    for (const item of items) {
      const key = keepKey(connectionId, item)

      if (doomed.has(key) && !isDeleted({ connectionId, item })) {
        records[key] = { connectionId, item }
        doomed.delete(key)
      }
    }
  }

  const left = (list: KeepList): KeepList =>
    Object.fromEntries(Object.entries(list).filter(([key]) => !doomed.has(key)))

  return {
    ...keep,
    collections: keep.collections.map(entry => ({ ...entry, items: left(entry.items) })),
    favorites: left(keep.favorites),
    hidden: left(keep.hidden),
    recent: left(keep.recent),
    records
  }
}

/** Every connection with stored lists, opened in this window or not. */
function storedOwners(): string[] {
  try {
    const { localStorage } = window

    return Array.from({ length: localStorage.length }, (_, index) => localStorage.key(index) ?? '')
      .filter(key => key.startsWith(KEY_PREFIX))
      .map(key => key.slice(KEY_PREFIX.length))
  } catch {
    return []
  }
}

/** The user deleted a chat and its machine confirmed it: drop what the lists kept about it. `ids`
 *  are every id the chat has had; `owns` tells its connection and profile from a same-id chat's. */
export function forgetDeletedChat(
  ids: Iterable<null | string | undefined>,
  owns: (connectionId: string, profile: string) => boolean
): void {
  const gone = new Set(ids)

  deletedChats.push(
    ({ connectionId, item }) => gone.has(item.sessionId) && owns(connectionId, item.profile || 'default')
  )

  for (const owner of storedOwners()) {
    if (Object.values(decodeLibraryKeep(readKey(storageKey(owner))).records).some(isDeleted)) {
      updateLibraryKeep(owner, keep => keep)
    }
  }
}

// ── An agent renamed or deleted ────────────────────────────────────────────

/** The changes since this window started. An Undo applies those made after its lists were read; they
 *  never apply to anything saved later, which may belong to a new agent of the old name. */
const agentChanges: AgentChange[] = []

let agentChannel: BroadcastChannel | null = null

/** The key after the change, or null when its agent is gone. Read from the key itself, because an
 *  inline image has no record. */
function changedKey(key: string, { connectionId, from, to }: AgentChange): null | string {
  const [connection, profile, ...rest] = key.split('\u0000')

  if (connection !== connectionId || normalizeProfileKey(profile) !== from) {
    return key
  }

  return to === null ? null : chatKey(connection, to, rest.join('\u0000'))
}

function applyAgentChange(keep: LibraryKeep, change: AgentChange): LibraryKeep {
  const moved = (list: KeepList): KeepList => {
    const next: KeepList = {}

    for (const [key, at] of Object.entries(list)) {
      const target = changedKey(key, change)

      if (target !== null) {
        next[target] = Math.max(at, next[target] ?? at)
      }
    }

    return next
  }

  const records: Record<string, KeptRecord> = {}

  for (const [key, record] of Object.entries(keep.records)) {
    const target = changedKey(key, change)

    if (target !== null) {
      records[target] =
        target === key ? record : { ...record, item: { ...record.item, profile: change.to ?? undefined } }
    }
  }

  return {
    ...keep,
    collections: keep.collections.map(entry => ({ ...entry, items: moved(entry.items) })),
    favorites: moved(keep.favorites),
    hidden: moved(keep.hidden),
    recent: moved(keep.recent),
    records
  }
}

// The agent's items follow it in every stored list; a same-named agent of another connection keeps its own.
onAgentChange(change => {
  listen()
  agentChanges.push(change)

  for (const owner of storedOwners()) {
    const lists = listsOf(decodeLibraryKeep(readKey(storageKey(owner))))

    if (lists.some(list => Object.keys(list).some(key => changedKey(key, change) !== key))) {
      updateLibraryKeep(owner, keep => applyAgentChange(keep, change))
    }
  }

  agentChannel?.postMessage(change)
})

/** Apply a change to what is stored now and write it. False when this browser could not store it;
 *  the lists then stay as they were instead of showing something the next start would lose. */
export function updateLibraryKeep(owner: string, change: (keep: LibraryKeep) => LibraryKeep): boolean {
  listen()

  const next = pruneRecords(dropDeletedChats(owner, change(decodeLibraryKeep(readKey(storageKey(owner))))))

  if (!writeKey(storageKey(owner), JSON.stringify(next))) {
    return false
  }

  $libraryKeep.set({ ...$libraryKeep.get(), [owner]: next })

  return true
}

/** The connection was removed and can never be reached again: drop its lists. */
export function forgetLibraryKeep(connectionId: string): void {
  const { [connectionId]: _forgotten, ...rest } = $libraryKeep.get()

  writeKey(storageKey(connectionId), null)
  $libraryKeep.set(rest)
}

export const newKeepId = () => `${Date.now().toString(36)}${Math.random().toString(36).slice(2, 8)}`

const without = (list: KeepList, key: string): KeepList =>
  Object.fromEntries(Object.entries(list).filter(([entry]) => entry !== key))

function withRecord(keep: LibraryKeep, connectionId: string, item: ArtifactRecord): LibraryKeep {
  // An inline image's bytes stay in its chat.
  if (item.value.length > MAX_STORED_VALUE_CHARS || item.href.length > MAX_STORED_VALUE_CHARS) {
    return keep
  }

  return { ...keep, records: { ...keep.records, [keepKey(connectionId, item)]: { connectionId, item } } }
}

/** Put an item in a built-in list, or take it out. */
export function setListed(
  list: 'favorites' | 'hidden',
  connectionId: string,
  item: ArtifactRecord,
  listed: boolean,
  now = Date.now()
) {
  const key = keepKey(connectionId, item)

  return (keep: LibraryKeep): LibraryKeep =>
    listed
      ? withRecord({ ...keep, [list]: { ...keep[list], [key]: now } }, connectionId, item)
      : { ...keep, [list]: without(keep[list], key) }
}

/** Remember an opened item, most recent first, at most {@link MAX_RECENT_ITEMS}. */
export function addRecent(connectionId: string, item: ArtifactRecord, now = Date.now()) {
  return (keep: LibraryKeep): LibraryKeep => {
    const recent = Object.entries({ ...keep.recent, [keepKey(connectionId, item)]: now })
      .sort((left, right) => right[1] - left[1])
      .slice(0, MAX_RECENT_ITEMS)

    return withRecord({ ...keep, recent: Object.fromEntries(recent) }, connectionId, item)
  }
}

export function setInCollection(
  id: string,
  connectionId: string,
  item: ArtifactRecord,
  member: boolean,
  now = Date.now()
) {
  const key = keepKey(connectionId, item)

  return (keep: LibraryKeep): LibraryKeep => {
    const collections = keep.collections.map(entry =>
      entry.id === id ? { ...entry, items: member ? { ...entry.items, [key]: now } : without(entry.items, key) } : entry
    )

    return member ? withRecord({ ...keep, collections }, connectionId, item) : { ...keep, collections }
  }
}

export function addCollection(collection: LibraryCollection) {
  return (keep: LibraryKeep): LibraryKeep => ({ ...keep, collections: [...keep.collections, collection] })
}

export function renameCollection(id: string, name: string) {
  return (keep: LibraryKeep): LibraryKeep => ({
    ...keep,
    collections: keep.collections.map(entry => (entry.id === id ? { ...entry, name } : entry))
  })
}

/** Delete a collection and the saved searches that look inside it. No file is touched. */
export function removeCollection(id: string) {
  return (keep: LibraryKeep): LibraryKeep => ({
    ...keep,
    collections: keep.collections.filter(entry => entry.id !== id),
    searches: keep.searches.filter(entry => entry.view !== `collection:${id}`)
  })
}

/** Undo {@link removeCollection}, from the lists as they were before it. Make it when the collection
 *  is removed: an agent renamed or deleted from then on is followed when the Undo runs. */
export function restoreCollection(id: string, before: LibraryKeep) {
  const seen = agentChanges.length

  return (keep: LibraryKeep): LibraryKeep => {
    if (keep.collections.some(entry => entry.id === id)) {
      return keep
    }

    const then = agentChanges.slice(seen).reduce(applyAgentChange, before)

    return {
      ...keep,
      collections: [...keep.collections, ...then.collections.filter(entry => entry.id === id)],
      records: { ...then.records, ...keep.records },
      searches: [...keep.searches, ...then.searches.filter(entry => entry.view === `collection:${id}`)]
    }
  }
}

/** Whether another collection already has this name. */
export const collectionNameTaken = (keep: LibraryKeep, name: string, exceptId?: string): boolean =>
  keep.collections.some(entry => entry.id !== exceptId && entry.name.toLowerCase() === name.trim().toLowerCase())

export const sameSearch = (left: Omit<SavedSearch, 'id'>, right: Omit<SavedSearch, 'id'>): boolean =>
  left.query.trim().toLowerCase() === right.query.trim().toLowerCase() &&
  left.tab === right.tab &&
  left.view === right.view

// ── Reading the lists ──────────────────────────────────────────────────────

export interface KeptItems {
  chats: Record<string, IndexedChat>
  items: ArtifactRecord[]
  /** Listed items that cannot be shown: too large to store, and their chat left the recent window. */
  missing: number
}

/** The chat a stored record names, for the item actions once the index no longer follows it. */
function recordChat({ connectionId, item }: KeptRecord): IndexedChat {
  const profile = item.profile || 'default'

  return {
    connectionId,
    items: [],
    key: chatKey(connectionId, profile, item.sessionId),
    lastActive: item.timestamp,
    marker: null,
    profile,
    sessionId: item.sessionId,
    title: item.sessionTitle,
    updatedAt: 0
  }
}

/** A view's list, or null for everything (also when its collection is gone). */
export function viewList(keep: LibraryKeep, view: LibraryView): KeepList | null {
  if (view === 'favorites' || view === 'recent' || view === 'hidden') {
    return keep[view]
  }

  return keep.collections.find(entry => `collection:${entry.id}` === view)?.items ?? null
}

/** A view's items over the index: the index's copy of an item when it has one, else the stored
 *  record. Hidden items are left out everywhere but in Hidden. */
export function itemsInView(
  keep: LibraryKeep,
  view: LibraryView,
  index: { chats: Record<string, IndexedChat>; items: readonly ArtifactRecord[]; keys: ReadonlyMap<string, string> }
): KeptItems {
  const list = viewList(keep, view)
  const keyOf = (item: ArtifactRecord) => index.keys.get(item.id) ?? ''

  if (!list) {
    return { chats: index.chats, items: index.items.filter(item => !(keyOf(item) in keep.hidden)), missing: 0 }
  }

  const live = new Map(index.items.map(item => [keyOf(item), item]))
  const chats = { ...index.chats }
  const items: ArtifactRecord[] = []
  let missing = 0

  for (const [key] of Object.entries(list).sort((left, right) => right[1] - left[1])) {
    if (view !== 'hidden' && key in keep.hidden) {
      continue
    }

    const record = keep.records[key]
    const item = live.get(key) ?? record?.item

    if (!item) {
      missing += 1

      continue
    }

    if (record && !live.has(key)) {
      const chat = recordChat(record)
      chats[chat.key] ??= chat
    }

    items.push(item)
  }

  return { chats, items, missing }
}

export function _resetLibraryKeepForTests(): void {
  agentChanges.length = 0
  deletedChats.length = 0
  $libraryKeep.set({})
}
