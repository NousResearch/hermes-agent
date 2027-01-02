/**
 * What Hermes made, as the gateway lists it: one list per connection, asked for whole
 * (`GET /api/profiles/library-items`). The Library, the chat items panel and classic's Artifacts
 * page all read it. Nothing here reads a transcript: the gateway decides what counts.
 *
 * The last list is kept in localStorage, so a page paints at once and a gateway that cannot be
 * reached still shows what it last listed.
 */
import { atom } from 'nanostores'

import { getLibraryItems, getLibraryItemsFresh, type LibraryItemRow } from '@/api/library-items'
import { artifactHref, artifactIdentity, artifactLabel, type ArtifactRecord } from '@/app/artifacts/artifact-utils'
import { isUnroutedRestPath } from '@/lib/gateway-rpc'
import { readJson, writeJson } from '@/lib/storage'

import { $activeConnectionId } from './connections'
import { onResetLibraryItems, resetLibraryItems } from './library-items-reset'
import { $removedSessionIds } from './session-removal'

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

/** The rows without those of chats deleted or archived in this window: an answer or a kept list may
 *  be older than the removal. */
function stillThere(rows: LibraryItemRow[]): LibraryItemRow[] {
  const gone = $removedSessionIds.get()

  return gone.size > 0 ? rows.filter(row => !gone.has(row.session_id)) : rows
}

function stored(owner: string): Partial<LibraryItems> {
  const kept = readJson<StoredList>(STORAGE_KEY)

  return kept?.owner === owner && Array.isArray(kept.rows)
    ? { ...listingOf(owner, stillThere(kept.rows)), checkedAt: kept.checkedAt }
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

/**
 * Why the list is asked for.
 * - `open`: the person opened the page. The answer shows at once.
 * - `refresh`: they pressed Refresh. The answer shows at once.
 * - `changed`: a reply finished or a chat moved on while they may be reading. An answer that adds items
 *   waits in `waiting` until they ask to see it.
 * - `back`: the window came back to a list gone stale. It waits the same way.
 */
export type LibraryCue = 'back' | 'changed' | 'open' | 'refresh'

interface Reading {
  done: Promise<void>
  /** Whether the answer shows at once; the page opening during a read it did not start makes it so. */
  atOnce: boolean
  /** The one read to make after this one, for what happened since this one began. */
  next: 'changed' | 'refresh' | null
  after: Promise<void> | null
}

const reading = new Map<string, Reading>()

/** Owners whose last read was retired: a request of it may still be out, so the next read makes its own. */
const stale = new Set<string>()

/**
 * Ask the gateway for its list. While a read is under way, `open` and `back` are answered by it. A
 * `changed` or a `refresh` is not: that read began before the change or the keypress, so one more read
 * follows it, however many of them arrive meanwhile.
 */
export function refreshLibraryItems(cue: LibraryCue, owner = activeLibraryOwner()): Promise<void> {
  const running = reading.get(owner)

  if (running && (cue === 'open' || cue === 'back')) {
    running.atOnce ||= cue === 'open'

    return running.done
  }

  if (running) {
    running.next = running.next === 'refresh' ? 'refresh' : (cue as 'changed' | 'refresh')
    running.after ??= running.done.then(() => refreshLibraryItems(running.next ?? 'changed', owner))

    return running.after
  }

  set(owner, { refreshing: true })

  const current: Reading = {
    after: null,
    atOnce: cue === 'open' || cue === 'refresh',
    done: Promise.resolve(),
    next: null
  }

  // A bridge that is not there throws at once: that is a failed read like any other.
  const ask = async () => (stale.delete(owner) ? getLibraryItemsFresh(owner) : getLibraryItems(owner))
  // False once this read is retired: nothing it brings is written.
  const isCurrent = () => reading.get(owner) === current

  current.done = ask()
    .then(
      answer => {
        if (!isCurrent()) {
          return
        }

        const rows = stillThere(answer.items)
        const listing = listingOf(owner, rows)
        const held = libraryItemsOf(owner)
        const added = !current.atOnce && held.items.length > 0 ? addedCount(held.items, listing.items) : 0

        const checkedAt = Date.now()

        keep(owner, rows, checkedAt)
        set(owner, {
          ...(added > 0 ? { waiting: { ...listing, added } } : { ...listing, waiting: null }),
          checkedAt,
          error: null,
          outdated: false,
          unread: (answer.errors ?? []).map(entry => entry.profile)
        })
      },
      (error: unknown) => {
        if (!isCurrent()) {
          return
        }

        // A gateway from before the list answers its catch-all, or refuses the path as a profile name.
        const outdated = isUnroutedRestPath(error) || /(?:^\s*|error:\s*)40[45]\b/i.test(String(error))

        set(owner, outdated ? { checkedAt: Date.now(), error: null, outdated: true } : { error })
      }
    )
    .finally(() => {
      if (isCurrent()) {
        reading.delete(owner)
        set(owner, { refreshing: false })
      }
    })

  reading.set(owner, current)

  return current.done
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
    void refreshLibraryItems('changed', owner)
  }
}

// A chat deleted or archived here leaves every list this window holds, and the list kept for the next
// visit, at once: its file names do not wait for the next read. The gateway is then asked again, which
// also brings back a chat whose removal was undone.
$removedSessionIds.listen(gone => {
  const kept = readJson<StoredList>(STORAGE_KEY)

  if (kept && Array.isArray(kept.rows) && kept.rows.some(row => gone.has(row.session_id))) {
    writeJson(STORAGE_KEY, { ...kept, rows: kept.rows.filter(row => !gone.has(row.session_id)) })
  }

  const without = (listing: LibraryListing): LibraryListing => {
    const chats = Object.fromEntries(Object.entries(listing.chats).filter(([, chat]) => !gone.has(chat.sessionId)))

    return { chats, items: itemsOfChats(chats) }
  }

  for (const [owner, held] of Object.entries($libraryItems.get())) {
    set(owner, { ...without(held), waiting: held.waiting && { ...without(held.waiting), added: held.waiting.added } })
    void refreshLibraryItems('changed', owner)
  }
})

/** A connection that can never be dialled again, or now points somewhere else: drop what is held and
 *  kept for it, here and in the artifacts' list. */
export function forgetLibraryItems(connectionId: string): void {
  resetLibraryItems(ownerKeyOf(connectionId))
}

// One owner's backend changed, or a soft gateway switch changed them all (the next backend can reuse
// these owner ids). A read under way is of the old backend: it is retired, so its answer fills nothing,
// and the next read does not share its request.
onResetLibraryItems(owner => {
  for (const retired of owner ? [owner] : [...reading.keys()]) {
    reading.delete(retired)
    stale.add(retired)
  }

  const { [owner ?? '']: _forgotten, ...rest } = $libraryItems.get()

  $libraryItems.set(owner ? rest : {})

  if (!owner || readJson<StoredList>(STORAGE_KEY)?.owner === owner) {
    writeJson(STORAGE_KEY, null)
  }
})

export function _resetLibraryItemsForTests(): void {
  reading.clear()
  stale.clear()
  $libraryItems.set({})
}
