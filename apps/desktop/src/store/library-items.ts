/**
 * What Hermes made, as the gateway lists it: one list per connection, asked for whole
 * (`GET /api/profiles/library-items`). The Library, the chat items panel and classic's Artifacts
 * page all read it. Nothing here reads a transcript: the gateway decides what counts.
 *
 * The last list is kept in localStorage, so a page paints at once and a gateway that cannot be
 * reached still shows what it last listed.
 */
import { atom } from 'nanostores'

import { getLibraryItems, type LibraryItemRow } from '@/api/library-items'
import { artifactHref, artifactIdentity, artifactLabel, type ArtifactRecord } from '@/app/artifacts/artifact-utils'
import { isUnroutedRestPath } from '@/lib/gateway-rpc'
import { readJson, writeJson } from '@/lib/storage'

import { $activeConnectionId } from './connections'
import { onResetLibraryItems } from './library-items-reset'

/** The chat an item came from, with the chat's own items newest first. */
export interface IndexedChat {
  /** `chatKey(connection, profile, sessionId)`. */
  key: string
  sessionId: string
  profile: string
  connectionId: string
  title: string
  lastActive: number
  items: ArtifactRecord[]
}

export const chatKey = (connectionId: string, profile: string, sessionId: string) =>
  `${connectionId}\u0000${profile || 'default'}\u0000${sessionId}`

export const ownerKeyOf = (connectionId: null | string | undefined) => connectionId?.trim() || 'local'

export const activeLibraryOwner = () => ownerKeyOf($activeConnectionId.get())

export interface LibraryListing {
  /** Every item, newest first. */
  items: ArtifactRecord[]
  chats: Record<string, IndexedChat>
}

export interface LibraryItems extends LibraryListing {
  /** When the gateway last answered (ms); null when it never has. */
  checkedAt: null | number
  refreshing: boolean
  error: unknown
  /** The gateway predates the list: that machine needs an update. */
  outdated: boolean
  /** Profiles whose chats the gateway could not read. */
  unread: string[]
  /** A newer list that adds items, held back so nothing moves under the reader. */
  waiting: null | (LibraryListing & { added: number })
}

const EMPTY: LibraryItems = {
  chats: {},
  checkedAt: null,
  error: null,
  items: [],
  outdated: false,
  refreshing: false,
  unread: [],
  waiting: null
}

export const $libraryItems = atom<Record<string, LibraryItems>>({})

const STORAGE_KEY = 'hermes.desktop.libraryItems.v1'
/** A list longer than this is not kept: the next open asks the gateway first. */
const MAX_STORED_CHARS = 2_000_000

interface StoredList {
  checkedAt: number
  owner: string
  rows: LibraryItemRow[]
}

/** The chats' own items as one list, newest first. A file two chats name is listed once, by its newest mention. */
export function itemsOfChats(chats: Record<string, IndexedChat>): ArtifactRecord[] {
  const seen = new Set<string>()

  return Object.values(chats)
    .flatMap(chat => chat.items)
    .sort((left, right) => right.timestamp - left.timestamp)
    .filter(item => {
      const file = `${item.profile}\n${artifactIdentity(item.value)}`

      return !seen.has(file) && Boolean(seen.add(file))
    })
}

function listingOf(owner: string, rows: readonly LibraryItemRow[]): LibraryListing {
  const chats: Record<string, IndexedChat> = {}

  for (const row of rows) {
    const key = chatKey(owner, row.profile, row.session_id)
    const title = row.session_title || 'Untitled session'

    const chat = (chats[key] ??= {
      connectionId: owner,
      items: [],
      key,
      lastActive: row.last_active,
      profile: row.profile || 'default',
      sessionId: row.session_id,
      title
    })

    chat.items.push({
      href: artifactHref(row.value, row.profile, row.session_id),
      id: `${row.session_id}:${artifactIdentity(row.value)}`,
      kind: row.kind,
      label: artifactLabel(row.value),
      messageId: row.message_id,
      profile: row.profile,
      sessionId: row.session_id,
      sessionTitle: title,
      timestamp: row.timestamp,
      value: row.value,
      ...(row.on_user_device ? { onUserDevice: true } : {}),
      ...(row.missing ? { missing: true } : {})
    })
  }

  return { chats, items: itemsOfChats(chats) }
}

function stored(owner: string): Partial<LibraryItems> {
  const kept = readJson<StoredList>(STORAGE_KEY)

  return kept?.owner === owner && Array.isArray(kept.rows)
    ? { ...listingOf(owner, kept.rows), checkedAt: kept.checkedAt }
    : {}
}

function keep(owner: string, rows: LibraryItemRow[], checkedAt: number): void {
  const list: StoredList = { checkedAt, owner, rows }

  writeJson(STORAGE_KEY, JSON.stringify(list).length > MAX_STORED_CHARS ? null : list)
}

/** The owner's list as this window holds it, else as it was last kept. */
export function libraryItemsOf(owner: string): LibraryItems {
  return $libraryItems.get()[owner] ?? { ...EMPTY, ...stored(owner) }
}

function set(owner: string, change: Partial<LibraryItems>): void {
  $libraryItems.set({
    ...$libraryItems.get(),
    [owner]: { ...libraryItemsOf(owner), ...change }
  })
}

/** How many of `next` the reader has not seen: new items, and files made again since. */
function addedCount(shown: readonly ArtifactRecord[], next: readonly ArtifactRecord[]): number {
  const seen = new Map(shown.map(item => [`${item.profile}\n${item.id}`, item.timestamp]))

  return next.filter(item => (seen.get(`${item.profile}\n${item.id}`) ?? -1) < item.timestamp).length
}

const inFlight = new Map<string, Promise<void>>()

/**
 * Ask the gateway for its list. `asked`: the person opened the page or pressed Refresh, so the
 * answer shows at once. `noticed`: something changed while they may be reading, so an answer that
 * adds items waits in `waiting` until they ask to see it.
 */
export function refreshLibraryItems(how: 'asked' | 'noticed', owner = activeLibraryOwner()): Promise<void> {
  const running = inFlight.get(owner)

  if (running) {
    return running
  }

  set(owner, { refreshing: true })

  const run = getLibraryItems(owner)
    .then(
      answer => {
        const listing = listingOf(owner, answer.items)
        const held = libraryItemsOf(owner)
        const added = how === 'noticed' && held.items.length > 0 ? addedCount(held.items, listing.items) : 0

        const checkedAt = Date.now()

        keep(owner, answer.items, checkedAt)
        set(owner, {
          ...(added > 0 ? { waiting: { ...listing, added } } : { ...listing, waiting: null }),
          checkedAt,
          error: null,
          outdated: false,
          unread: (answer.errors ?? []).map(entry => entry.profile)
        })
      },
      (error: unknown) => {
        // A gateway from before the list answers its catch-all, or refuses the path as a profile name.
        const outdated = isUnroutedRestPath(error) || /(?:^\s*|error:\s*)40[45]\b/i.test(String(error))

        set(owner, outdated ? { checkedAt: Date.now(), error: null, outdated: true } : { error })
      }
    )
    .finally(() => {
      inFlight.delete(owner)
      set(owner, { refreshing: false })
    })

  inFlight.set(owner, run)

  return run
}

/** Show the list that was held back. */
export function showWaitingLibraryItems(owner = activeLibraryOwner()): void {
  const { waiting } = libraryItemsOf(owner)

  if (waiting) {
    set(owner, { chats: waiting.chats, items: waiting.items, waiting: null })
  }
}

/** A turn finished or a chat went away: if this window has shown the list, ask for it again. */
export function noteLibraryChanged(owner = activeLibraryOwner()): void {
  if ($libraryItems.get()[owner]) {
    void refreshLibraryItems('noticed', owner)
  }
}

/** A connection that can never be dialled again: drop what is held and kept for it. */
export function forgetLibraryItems(connectionId: string): void {
  const owner = ownerKeyOf(connectionId)
  const { [owner]: _forgotten, ...rest } = $libraryItems.get()

  $libraryItems.set(rest)

  if (readJson<StoredList>(STORAGE_KEY)?.owner === owner) {
    writeJson(STORAGE_KEY, null)
  }
}

// A soft gateway switch: the next backend can reuse these owner ids.
onResetLibraryItems(() => {
  $libraryItems.set({})
  writeJson(STORAGE_KEY, null)
})

export function _resetLibraryItemsForTests(): void {
  inFlight.clear()
  $libraryItems.set({})
}
