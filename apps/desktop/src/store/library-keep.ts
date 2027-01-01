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
  type ArtifactFilter,
  artifactIdentity,
  type ArtifactKind,
  type ArtifactRecord,
  FILTER_OF_KIND
} from '@/app/artifacts/artifact-utils'
import { readKey, writeKey } from '@/lib/storage'
import { chatKey, type IndexedChat, libraryItemsOf } from '@/store/library-items'

import { type AgentChange, onAgentChange } from './agent-change'
import { normalizeProfileKey } from './profile'

const KEY_PREFIX = 'hermes:library-keep:v1:'

export const MAX_RECENT_ITEMS = 50

/** Item key → when it was added (ms). */
export type KeepList = Record<string, number>

export interface KeptRecord {
  connectionId: string
  item: ArtifactRecord
  /** An inline image's bytes were too large to store: only its identity and chat are kept, so the
   *  lists can still report it missing and a deleted chat still takes it away. */
  valueOmitted?: true
}

export interface LibraryCollection {
  id: string
  name: string
  items: KeepList
}

/** Which part of the Library is shown: everything, one of the built-in lists, or a collection. */
export type LibraryView = 'all' | 'favorites' | 'hidden' | 'recent' | `collection:${string}`

/** How a saved search browses the Library: layout, order, date range and source filters. */
export interface SavedBrowse {
  chat: string
  connection: string
  days: string
  profile: string
  sort: string
}

export const DEFAULT_SAVED_BROWSE: SavedBrowse = {
  chat: '',
  connection: '',
  days: '',
  profile: '',
  sort: 'newest'
}

/** Whose artifacts, how widely shared and in what order: the Artifacts tab's own choices. */
export interface SavedArtifactBrowse {
  access: string
  scope: string
  sort: string
}

export interface SavedSearch {
  browse: SavedBrowse
  id: string
  query: string
  tab: ArtifactFilter
  view: LibraryView
  /** Kept with a search of the Artifacts tab. */
  artifacts?: SavedArtifactBrowse
  /** Saved on the Files tab of an earlier Library, which has no tab now: everything but pictures and
   *  hosted artifacts. */
  files?: true
}

export interface LibraryKeep {
  collections: LibraryCollection[]
  favorites: KeepList
  hidden: KeepList
  recent: KeepList
  /** The record of every item a list names; an inline `data:` image too large to store is a marker
   *  without its bytes. */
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

/** A value longer than this is not an address worth keeping. */
const MAX_STORED_VALUE_CHARS = 2048

type Raw = Record<string, unknown>

const isRaw = (value: unknown): value is Raw => typeof value === 'object' && value !== null && !Array.isArray(value)
const isText = (value: unknown): value is string => typeof value === 'string' && value.length > 0
const textOf = (value: unknown) => (typeof value === 'string' ? value : '')

/** A search saved before browse filters existed reads as the default browse. */
function decodeBrowse(raw: unknown): SavedBrowse {
  if (!isRaw(raw)) {
    return DEFAULT_SAVED_BROWSE
  }

  return {
    chat: textOf(raw.chat),
    connection: textOf(raw.connection),
    days: textOf(raw.days),
    profile: textOf(raw.profile),
    sort: textOf(raw.sort) || DEFAULT_SAVED_BROWSE.sort
  }
}

/** The tab a saved search opens; one saved by an earlier Library opens the nearest tab it still has. */
const SAVED_TABS: Record<string, ArtifactFilter> = {
  all: 'all',
  artifact: 'artifact',
  document: 'document',
  file: 'all',
  image: 'media',
  media: 'media',
  other: 'other'
}

function decodeList(raw: unknown): KeepList {
  return isRaw(raw)
    ? Object.fromEntries(Object.entries(raw).filter((entry): entry is [string, number] => Number.isFinite(entry[1])))
    : {}
}

/** The documents and videos among files, as the gateway classes them (hermes_cli/library_items.py). */
const KIND_OF_ENDING: Record<string, ArtifactKind> = Object.fromEntries([
  ...'mp4 mov webm mkv avi m4v'.split(' ').map(ending => [ending, 'video']),
  ...'pdf md markdown txt rtf doc docx odt ppt pptx xls xlsx ods csv tsv html htm epub'
    .split(' ')
    .map(ending => [ending, 'document'])
])

/** An earlier Library called every file that is not a picture `file`: what it saved is classed by its ending. */
const savedKind = (kind: ArtifactKind, value: unknown): ArtifactKind =>
  (kind === 'file' && KIND_OF_ENDING[/\.([a-z0-9]+)$/i.exec(textOf(value))?.[1]?.toLowerCase() ?? '']) || kind

function decodeRecord(raw: unknown): KeptRecord | null {
  if (!isRaw(raw) || !isText(raw.connectionId) || !isRaw(raw.item)) {
    return null
  }

  const { href, id, kind, label, messageId, onUserDevice, profile, sessionId, sessionTitle, timestamp, value } = raw.item
  // A value too large to store is kept as a marker: the chat it names is still deleted later.
  const omitted = raw.valueOmitted === true

  if (![id, sessionId].every(isText) || (!omitted && ![href, value].every(isText))) {
    return null
  }

  // A kind this build does not list (a link, kept by an earlier Library) is not read back.
  if (!Object.hasOwn(FILTER_OF_KIND, kind as string) || !Number.isFinite(timestamp) || typeof label !== 'string') {
    return null
  }

  return {
    connectionId: raw.connectionId,
    item: {
      href: isText(href) ? href : '',
      id,
      kind: savedKind(kind as ArtifactKind, value),
      label,
      profile: isText(profile) ? profile : 'default',
      sessionId,
      sessionTitle: typeof sessionTitle === 'string' ? sessionTitle : '',
      timestamp,
      value: isText(value) ? value : '',
      // The row that made it: Details finds the request by it once the chat is no longer listed.
      ...(Number.isFinite(messageId) ? { messageId } : {}),
      ...(onUserDevice === true ? { onUserDevice: true } : {})
    } as ArtifactRecord,
    ...(omitted ? { valueOmitted: true as const } : {})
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

  const stored: LibraryKeep = {
    collections: decodeArray(raw.collections, entry =>
      isText(entry.id) && isText(entry.name) ? { id: entry.id, items: decodeList(entry.items), name: entry.name } : null
    ),
    favorites: decodeList(raw.favorites),
    hidden: decodeList(raw.hidden),
    recent: decodeList(raw.recent),
    records: decodeRecords(raw.records),
    searches: decodeArray(raw.searches, entry =>
      isText(entry.id) && typeof entry.query === 'string' && isText(entry.view) && isText(entry.tab) && entry.tab in SAVED_TABS
        ? {
            browse: decodeBrowse(entry.browse),
            id: entry.id,
            query: entry.query,
            tab: SAVED_TABS[entry.tab],
            view: entry.view as LibraryView,
            ...(isRaw(entry.artifacts) && {
              artifacts: {
                access: textOf(entry.artifacts.access),
                scope: textOf(entry.artifacts.scope),
                sort: textOf(entry.artifacts.sort)
              }
            }),
            ...((entry.tab === 'file' || entry.files === true) && { files: true as const })
          }
        : null
    )
  }

  return pruneKept(stored)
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

/** Keep the lists and their records in step: every listed key has a record, and every record is
 *  listed. A key left without one (a value too large to store, written by an older version) could
 *  never be shown or cleaned up, so it goes. */
function pruneKept(keep: LibraryKeep): LibraryKeep {
  const lists = listsOf(keep)
  const records = Object.fromEntries(
    Object.entries(keep.records).filter(([key]) => lists.some(list => key in list))
  )
  const kept = (list: KeepList): KeepList =>
    Object.fromEntries(Object.entries(list).filter(([key]) => key in records))

  return {
    ...keep,
    collections: keep.collections.map(entry => ({ ...entry, items: kept(entry.items) })),
    favorites: kept(keep.favorites),
    hidden: kept(keep.hidden),
    recent: kept(keep.recent),
    records
  }
}

/** The chats deleted in this window, so an Undo holding older lists cannot bring their records back. */
const deletedChats: Array<(record: KeptRecord) => boolean> = []

/** Profile names a record may have had before an agent rename in this window: a delete recorded
 *  under the old name still owns the record an Undo replays under the new one. */
function previousProfiles(connectionId: string, profile: string): string[] {
  const names = new Set([profile])

  for (const change of agentChanges) {
    if (change.connectionId !== connectionId) {
      continue
    }

    for (const name of [...names]) {
      if (name === change.to) {
        names.add(change.from)
      }
    }
  }

  return [...names]
}

const isDeleted = (record: KeptRecord): boolean => {
  if (deletedChats.some(matches => matches(record))) {
    return true
  }

  const named = record.item.profile || 'default'

  return previousProfiles(record.connectionId, named).some(
    profile =>
      profile !== named &&
      deletedChats.some(matches => matches({ ...record, item: { ...record.item, profile } }))
  )
}

/** Take deleted chats out of the lists. A file or link that a chat still in the index also names
 *  stays listed, with that chat's record. */
function dropDeletedChats(owner: string, keep: LibraryKeep): LibraryKeep {
  const doomed = new Set(Object.keys(keep.records).filter(key => isDeleted(keep.records[key])))

  if (!doomed.size) {
    return keep
  }

  const records = Object.fromEntries(Object.entries(keep.records).filter(([key]) => !doomed.has(key)))

  for (const { connectionId, items } of Object.values(libraryItemsOf(owner).chats)) {
    for (const item of items) {
      const key = keepKey(connectionId, item)

      if (doomed.has(key) && !isDeleted({ connectionId, item })) {
        records[key] = storedRecord(connectionId, item)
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

/** A hidden item's key after every agent rename this window has seen, for its Undo. */
export function currentKeepKey(key: string): string {
  return agentChanges.reduce((current, change) => changedKey(current, change) ?? '', key)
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
      // A marker names itself by its lists key, which carries the agent's name too.
      records[target] =
        target === key
          ? record
          : {
              ...record,
              item: {
                ...record.item,
                ...(record.valueOmitted ? { id: target } : {}),
                profile: change.to ?? undefined
              }
            }
    }
  }

  return {
    ...keep,
    collections: keep.collections.map(entry => ({ ...entry, items: moved(entry.items) })),
    favorites: moved(keep.favorites),
    hidden: moved(keep.hidden),
    recent: moved(keep.recent),
    records,
    searches: keep.searches.map(entry => ({ ...entry, browse: renamedBrowse(entry.browse, change) }))
  }
}

/** A saved search's source filters after an agent rename: the agent and a chat key that names it. */
function renamedBrowse(browse: SavedBrowse, change: AgentChange): SavedBrowse {
  const chat = browse.chat.split('\u0000')
  const chatRenamed =
    chat.length >= 3 && chat[0] === change.connectionId && normalizeProfileKey(chat[1]) === change.from
  const profileRenamed =
    browse.connection === change.connectionId &&
    Boolean(browse.profile) &&
    normalizeProfileKey(browse.profile) === change.from

  if (!chatRenamed && !profileRenamed) {
    return browse
  }

  return {
    ...browse,
    ...(profileRenamed ? { profile: change.to ?? '' } : {}),
    ...(chatRenamed
      ? { chat: change.to === null ? '' : chatKey(change.connectionId, change.to, chat.slice(2).join('\u0000')) }
      : {})
  }
}

// The agent's items follow it in every stored list; a same-named agent of another connection keeps its own.
onAgentChange(change => {
  listen()
  agentChanges.push(change)

  for (const owner of storedOwners()) {
    const stored = decodeLibraryKeep(readKey(storageKey(owner)))
    const listsRenamed = listsOf(stored).some(list => Object.keys(list).some(key => changedKey(key, change) !== key))
    const searchesRenamed = stored.searches.some(entry => renamedBrowse(entry.browse, change) !== entry.browse)

    if (listsRenamed || searchesRenamed) {
      updateLibraryKeep(owner, keep => applyAgentChange(keep, change))
    }
  }

  agentChannel?.postMessage(change)
})

/** Apply a change to what is stored now and write it. False when this browser could not store it;
 *  the lists then stay as they were instead of showing something the next start would lose. */
export function updateLibraryKeep(owner: string, change: (keep: LibraryKeep) => LibraryKeep): boolean {
  listen()

  const next = pruneKept(dropDeletedChats(owner, change(decodeLibraryKeep(readKey(storageKey(owner))))))

  if (!writeKey(storageKey(owner), JSON.stringify(next))) {
    return false
  }

  $libraryKeep.set({ ...$libraryKeep.get(), [owner]: next })

  return true
}

/** The connection was removed and can never be reached again: drop what its lists kept, and what
 *  any other connection's lists kept about it (a record names the connection it belongs to). */
export function forgetLibraryKeep(connectionId: string): void {
  const prefix = `${connectionId}\u0000`
  const withoutConnection = (keep: LibraryKeep): LibraryKeep => {
    const kept = (list: KeepList): KeepList =>
      Object.fromEntries(Object.entries(list).filter(([key]) => !key.startsWith(prefix)))

    return {
      ...keep,
      collections: keep.collections.map(entry => ({ ...entry, items: kept(entry.items) })),
      favorites: kept(keep.favorites),
      hidden: kept(keep.hidden),
      recent: kept(keep.recent),
      records: Object.fromEntries(
        Object.entries(keep.records).filter(
          ([key, record]) => !key.startsWith(prefix) && record.connectionId !== connectionId
        )
      )
    }
  }

  for (const owner of new Set([connectionId, ...storedOwners()])) {
    if (owner === connectionId) {
      writeKey(storageKey(owner), null)
      const { [owner]: _forgotten, ...rest } = $libraryKeep.get()

      $libraryKeep.set(rest)
      continue
    }

    if (storedOwnerHasConnection(owner, connectionId)) {
      updateLibraryKeep(owner, withoutConnection)
    }
  }
}

/** Whether an owner's stored lists mention a connection, so an unrelated bucket is not rewritten. */
function storedOwnerHasConnection(owner: string, connectionId: string): boolean {
  const keep = decodeLibraryKeep(readKey(storageKey(owner)))
  const named = (list: KeepList) => Object.keys(list).some(key => key.startsWith(`${connectionId}\u0000`))

  return (
    named(keep.favorites) ||
    named(keep.hidden) ||
    named(keep.recent) ||
    keep.collections.some(entry => named(entry.items)) ||
    Object.values(keep.records).some(record => record.connectionId === connectionId)
  )
}

export const newKeepId = () => `${Date.now().toString(36)}${Math.random().toString(36).slice(2, 8)}`

const without = (list: KeepList, key: string): KeepList =>
  Object.fromEntries(Object.entries(list).filter(([entry]) => entry !== key))

/** The record a list keeps for an item: the item itself, or only its chat when its bytes (its
 *  value, href, id or label) are too large to store. A large inline image stays cleanable this way
 *  even when another chat keeps it after a delete, and never writes its bytes. */
function storedRecord(connectionId: string, item: ArtifactRecord): KeptRecord {
  const key = keepKey(connectionId, item)
  const large =
    item.value.length > MAX_STORED_VALUE_CHARS ||
    item.href.length > MAX_STORED_VALUE_CHARS ||
    item.id.length > MAX_STORED_VALUE_CHARS ||
    item.label.length > MAX_STORED_VALUE_CHARS

  if (!large) {
    return { connectionId, item }
  }

  return {
    connectionId,
    item: {
      href: '',
      id: key,
      kind: item.kind,
      label: '',
      profile: item.profile,
      sessionId: item.sessionId,
      sessionTitle: '',
      timestamp: item.timestamp,
      value: ''
    },
    valueOmitted: true
  }
}

function withRecord(keep: LibraryKeep, connectionId: string, item: ArtifactRecord): LibraryKeep {
  const key = keepKey(connectionId, item)

  return { ...keep, records: { ...keep.records, [key]: storedRecord(connectionId, item) } }
}

/** Put or take out a key as it is now (an Undo names the key after any agent rename). */
export function setListedKey(list: 'favorites' | 'hidden', key: string, listed: boolean, now = Date.now()) {
  return (keep: LibraryKeep): LibraryKeep => ({
    ...keep,
    [list]: listed ? { ...keep[list], [key]: now } : without(keep[list], key)
  })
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

/** The Artifacts tab's choices a search was saved with; they tell nothing apart on another tab. */
const artifactChoices = ({ artifacts, tab }: Omit<SavedSearch, 'id'>) =>
  tab === 'artifact' && artifacts ? `${artifacts.access}\n${artifacts.scope}\n${artifacts.sort}` : ''

export const sameSearch = (left: Omit<SavedSearch, 'id'>, right: Omit<SavedSearch, 'id'>): boolean =>
  left.query.trim().toLowerCase() === right.query.trim().toLowerCase() &&
  left.tab === right.tab &&
  left.view === right.view &&
  Boolean(left.files) === Boolean(right.files) &&
  artifactChoices(left) === artifactChoices(right) &&
  (Object.keys(DEFAULT_SAVED_BROWSE) as Array<keyof SavedBrowse>).every(
    key => left.browse[key] === right.browse[key]
  )

// ── Reading the lists ──────────────────────────────────────────────────────

export interface KeptItems {
  chats: Record<string, IndexedChat>
  items: ArtifactRecord[]
  /** How many of the view's listed items each kind names, its hidden ones included: a kind with
   *  none is empty, not filtered out. */
  kinds: Record<Exclude<ArtifactFilter, 'artifact'>, number>
  /** Listed items that cannot be shown: their bytes were too large to store, and their chat left
   *  the recent window. */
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
    profile,
    sessionId: item.sessionId,
    title: item.sessionTitle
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
  index: {
    chats: Record<string, IndexedChat>
    items: readonly ArtifactRecord[]
    keys?: ReadonlyMap<string, string>
    keyOf?: (item: ArtifactRecord) => string
  }
): KeptItems {
  const list = viewList(keep, view)
  const keyOf = index.keyOf ?? ((item: ArtifactRecord) => index.keys?.get(item.id) ?? '')
  const kinds: KeptItems['kinds'] = { all: 0, document: 0, media: 0, other: 0 }

  if (!list) {
    const shown = index.items.filter(item => !(keyOf(item) in keep.hidden))

    for (const item of shown) {
      kinds.all++
      kinds[FILTER_OF_KIND[item.kind]]++
    }

    return { chats: index.chats, items: shown, kinds, missing: 0 }
  }

  const live = new Map(index.items.map(item => [keyOf(item), item]))
  const chats = { ...index.chats }
  const items: ArtifactRecord[] = []
  let missing = 0

  for (const [key] of Object.entries(list).sort((left, right) => right[1] - left[1])) {
    const record = keep.records[key]
    // A marker without its bytes is only there to be cleaned up; it cannot be shown.
    const item = live.get(key) ?? (record?.valueOmitted ? undefined : record?.item)
    // Counted before the hidden filter: an item of this kind proves the kind is not empty, even
    // when this list (or Hidden) leaves it out.
    const hidden = view !== 'hidden' && key in keep.hidden

    if (!item) {
      if (!hidden) {
        missing += 1
      }

      continue
    }

    kinds.all++
    kinds[FILTER_OF_KIND[item.kind]]++

    if (hidden) {
      continue
    }

    if (record && !live.has(key)) {
      const chat = (chats[chatKey(record.connectionId, record.item.profile || 'default', record.item.sessionId)] ??=
        recordChat(record))
      // The rebuilt chat lists the saved files itself, so a text search inside an older file keeps
      // its hit on the machine that owns it.
      chat.items.push(item)
    }

    items.push(item)
  }

  return { chats, items, kinds, missing }
}

export function _resetLibraryKeepForTests(): void {
  agentChanges.length = 0
  deletedChats.length = 0
  $libraryKeep.set({})
}
