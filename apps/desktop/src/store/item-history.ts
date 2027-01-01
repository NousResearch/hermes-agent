/**
 * Older chats for the Library, past the item index's window of recent ones. Nothing here runs on its own: each
 * ask lists one more page of chats and reads the ones not read yet (from the gateway's kept items when it has
 * them, `chat-item-read.ts`). Held for this window only, apart from the stored index, so a long history neither
 * fills its storage nor is dropped when another window refreshes the recent chats. Pages are listed once; a
 * refresh re-lists only the page beside the recent window and the last one, so looking back costs one request
 * per ask, never one per page already looked at.
 */
import { atom } from 'nanostores'

import type { ArtifactLoadFailure } from '@/app/artifacts/artifact-utils'
import { artifactSessionTitle } from '@/app/artifacts/artifact-utils'
import { type IndexedChat, sessionMarker } from '@/app/artifacts/item-index-snapshot'
import { listAllProfileSessions } from '@/hermes'
import { libraryExcludedSessionSourceIds } from '@/lib/session-source'
import type { SessionInfo } from '@/types/hermes'

import { readChatItems } from './chat-item-read'
import { onResetItemHistory } from './item-history-reset'
import {
  activeItemIndexOwner,
  chatFromRow,
  failedProfiles,
  INDEXED_CHAT_WINDOW,
  indexedFromRow,
  ownerIndex,
  ownerKeyOf,
  REFRESH_CONCURRENCY,
  refreshItemIndex
} from './item-index'
import {
  $removedSessionIds,
  captureSessionTombstoneGenerations,
  type SessionTombstoneGenerationSnapshot,
  tombstoneLifecycleChanged
} from './session-removal'

export interface ItemHistory {
  /** Older chats already read, by chat key. */
  chats: Record<string, IndexedChat>
  /** Pages of older chats listed so far. */
  pages: number
  /** The list ended: every chat has been looked at. */
  complete: boolean
  /** Chats read of those this run has to read; null while idle or still listing. */
  progress: null | { done: number; total: number }
  loading: boolean
  /** The list of older chats could not be fetched, or not from every profile. */
  error: unknown
  /** Which ask failed, so Try again repeats it instead of looking one page further. */
  failedOp: null | 'load' | 'refresh'
  /** Older chats whose items could not be fetched. */
  failures: ArtifactLoadFailure[]
}

export const EMPTY_HISTORY: ItemHistory = {
  chats: {},
  pages: 0,
  complete: false,
  progress: null,
  loading: false,
  error: null,
  failedOp: null,
  failures: []
}

/** By owner (a connection), as the item index is. */
export const $itemHistory = atom<Record<string, ItemHistory>>({})

const running = new Map<string, Promise<void>>()

/** Every older row listed so far, by owner and chat key: a page is listed once, and a read is retried
 *  from here instead of asking the list for its page again. */
const listedRows = new Map<string, Map<string, SessionInfo>>()

const rowsOf = (owner: string): Map<string, SessionInfo> => {
  const held = listedRows.get(owner)

  if (held) {
    return held
  }

  const rows = new Map<string, SessionInfo>()
  listedRows.set(owner, rows)

  return rows
}

const historyOf = (owner: string) => $itemHistory.get()[owner] ?? EMPTY_HISTORY

function patch(owner: string, change: Partial<ItemHistory>): void {
  $itemHistory.set({ ...$itemHistory.get(), [owner]: { ...historyOf(owner), ...change } })
}

/** A run's ticket: forgetting an owner bumps it, so a listing or read still in flight cannot publish into the
 *  empty history of a connection that now points at another backend. */
const ownerGenerations = new Map<string, number>()

function forgetOwner(owner: string): void {
  ownerGenerations.set(owner, (ownerGenerations.get(owner) ?? 0) + 1)
  listedRows.delete(owner)
  running.delete(owner)
  const { [owner]: _forgotten, ...rest } = $itemHistory.get()

  $itemHistory.set(rest)
}

/** A saved connection's endpoint moved (same ``connectionId``): nothing listed from the old backend may answer. */
export function forgetItemHistoryOwner(connectionId: string): void {
  forgetOwner(ownerKeyOf(connectionId))
}

/** A soft gateway switch retires every connection's history, whatever id the next gateway reuses. */
export function clearItemHistory(): void {
  const owners = new Set([...Object.keys($itemHistory.get()), ...listedRows.keys(), ...running.keys()])

  for (const owner of owners) {
    forgetOwner(owner)
  }
}

onResetItemHistory(clearItemHistory)

/** A chat whose removal lifecycle moved while this run was listing or reading: never published under this run,
 *  even after the optimistic set prunes. The snapshot is taken before the list is asked, so a delete that begins
 *  and rolls back mid-read still counts as removed for this run only; the next run re-admits it. */
function removedSince(snapshot: SessionTombstoneGenerationSnapshot, row: SessionInfo): boolean {
  return $removedSessionIds.get().has(row.id) || tombstoneLifecycleChanged(snapshot, [row.id])
}

$removedSessionIds.listen(ids => {
  for (const [owner, history] of Object.entries($itemHistory.get())) {
    const chats = Object.fromEntries(Object.entries(history.chats).filter(([, chat]) => !ids.has(chat.sessionId)))

    if (Object.keys(chats).length < Object.keys(history.chats).length) {
      patch(owner, { chats })
    }
  }

  for (const rows of listedRows.values()) {
    for (const [key, row] of rows) {
      if (ids.has(row.id)) {
        rows.delete(key)
      }
    }
  }
})

interface OlderRows {
  complete: boolean
  /** Profiles the list could not read: their chats already held stay. */
  failed: Set<string>
  /** The highest page this ask listed. */
  last: number
  /** Every older row listed so far, this ask's included. */
  rows: Map<string, SessionInfo>
  /** The live keys of every page this refresh checked: a saved chat missing from it was deleted. */
  live: Set<string>
  /** The oldest ``last_active`` (seconds) on the last checked page; chats newer than it cannot sit beyond it. */
  tail: number
  /** Every chat the list counted. */
  total: number
}

/** Lists *pages* (1-based, past the recent window) and, when *further*, keeps going until a chat not held yet
 *  shows up. With several connected machines the window holds the newest chats of each, so a page can repeat
 *  it: the next page is asked instead. A refresh (*sweep*) lists every loaded page and, once all of them were
 *  read, drops saved chats missing from that live set, but only when the list shrank: chats a resume or new
 *  chats moved to a page it did not list never look deleted. */
async function listOlder(
  owner: string,
  pages: readonly number[],
  further: boolean,
  sweep: boolean,
  generation: number
): Promise<OlderRows> {
  const rows = rowsOf(owner)
  const found: OlderRows = {
    complete: false,
    failed: new Set(),
    last: pages.at(-1) ?? 0,
    rows,
    live: new Set(),
    tail: Infinity,
    total: 0
  }
  const held = { ...historyOf(owner).chats, ...ownerIndex(owner).snapshot.chats }
  const current = () => (ownerGenerations.get(owner) ?? 0) === generation
  let added = false

  const ask = async (page: number) => {
    const offset = page * INDEXED_CHAT_WINDOW

    if (!current()) {
      return
    }

    const list = await listAllProfileSessions(
      INDEXED_CHAT_WINDOW,
      1,
      'exclude',
      'recent',
      'all',
      // The same chats the recent window lists, or the pages past it would not line up with it.
      { excludeSources: libraryExcludedSessionSourceIds(), includeInternal: true },
      offset
    )

    if (!current()) {
      return
    }

    const total = list.total ?? 0

    for (const row of list.sessions) {
      const key = chatFromRow(owner, row).key

      found.live.add(key)
      rows.set(key, row)
      added ||= !(key in held)
    }

    failedProfiles(list.errors).forEach(profile => found.failed.add(profile))
    found.complete = offset + INDEXED_CHAT_WINDOW >= total
    found.last = page
    found.tail = list.sessions.reduce((oldest, row) => Math.min(oldest, row.last_active ?? Infinity), Infinity)
    found.total = total
  }

  for (const page of pages) {
    if (found.complete || !current()) {
      break
    }

    await ask(page)
  }

  while (further && !found.complete && !added && current()) {
    await ask(found.last + 1)
  }

  if (!found.failed.size && current()) {
    if (sweep) {
      // Chats are newest first: a saved chat missing from recent plus every checked page is gone if it is newer than
      // the last checked page's tail (no unchecked page can hold it) or the sweep reached the very end.
      const seen = new Set([...found.live, ...Object.keys(ownerIndex(owner).snapshot.chats)])
      const tailMs = found.tail * 1000

      for (const [key, row] of rows) {
        const saved = historyOf(owner).chats[key]
        const lastActive = saved?.lastActive ?? (row.last_active ?? 0) * 1000

        if (!seen.has(key) && (found.complete || lastActive > tailMs)) {
          rows.delete(key)
        }
      }
    }
  }

  return found
}

/** Reads the listed chats this window does not hold as they are now, publishing each as it lands. */
async function readOlder(
  owner: string,
  rows: Map<string, SessionInfo>,
  removalSnapshot: SessionTombstoneGenerationSnapshot,
  generation: number
): Promise<ArtifactLoadFailure[]> {
  const current = () => (ownerGenerations.get(owner) ?? 0) === generation
  const recent = ownerIndex(owner).snapshot.chats
  const held = historyOf(owner).chats

  const unread = [...rows].filter(
    ([key, row]) => recent[key]?.marker !== sessionMarker(row) && held[key]?.marker !== sessionMarker(row)
  )

  const failures: ArtifactLoadFailure[] = []
  let next = 0
  let done = 0

  if (current()) {
    patch(owner, { progress: { done, total: unread.length } })
  }

  const worker = async () => {
    // A switch of machine, or a connection whose endpoint moved, stops the reads: the row would dial the new one.
    while (next < unread.length && activeItemIndexOwner() === owner && current()) {
      const [key, row] = unread[next++]!

      if (removedSince(removalSnapshot, row)) {
        continue
      }

      const read = await readChatItems(row, () => activeItemIndexOwner() === owner)

      if (activeItemIndexOwner() !== owner || !current()) {
        return
      }

      done += 1
      failures.push(...read.failures)

      const chat = read.failures.length ? null : indexedFromRow(owner, row, read.artifacts, sessionMarker(row))
      const keep = chat && !removedSince(removalSnapshot, row)

      if (current()) {
        patch(owner, {
          progress: { done, total: unread.length },
          ...(keep ? { chats: { ...historyOf(owner).chats, [key]: chat } } : {})
        })
      }
    }
  }

  await Promise.all(Array.from({ length: Math.min(REFRESH_CONCURRENCY, unread.length) }, worker))

  return failures
}

/** Keeps what the list still names, under its current title; a chat deleted or archived elsewhere goes. */
function reconcile(
  owner: string,
  { failed, rows }: OlderRows,
  removalSnapshot: SessionTombstoneGenerationSnapshot
): Record<string, IndexedChat> {
  const chats: Record<string, IndexedChat> = {}

  for (const [key, chat] of Object.entries(historyOf(owner).chats)) {
    const row = rows.get(key)

    if (row && !removedSince(removalSnapshot, row)) {
      const title = artifactSessionTitle(row)

      chats[key] =
        chat.title === title
          ? chat
          : { ...chat, title, items: chat.items.map(item => ({ ...item, sessionTitle: title })) }
    } else if (failed.has(chat.profile)) {
      chats[key] = chat
    }
  }

  return chats
}

/** Chats the list gained since it was last checked: they push as many chats out of the recent window, onto the
 *  pages right behind it. */
function shiftedChats(before: null | number | undefined, after: null | number | undefined): number {
  return typeof before === 'number' && typeof after === 'number' ? Math.max(0, after - before) : 0
}

/** The pages this ask lists: one new page for a load more (plus any page a chat newly pushed out of the recent
 *  window landed on), or every loaded page for a refresh, plus the pages a burst shifted chats onto. */
function pagesToRead(owner: string, further: boolean, delta: number): number[] {
  const { pages } = historyOf(owner)
  const ahead = Math.ceil(Math.max(0, delta) / INDEXED_CHAT_WINDOW)

  if (further) {
    const gaps = Array.from({ length: ahead }, (_, index) => index + 1).filter(page => page <= pages + 1)
    const behind = Math.ceil(Math.max(0, -delta) / INDEXED_CHAT_WINDOW)
    const start = Math.max(1, pages - behind)
    const boundary = Array.from({ length: behind ? pages - start + 1 : 0 }, (_, index) => start + index)

    return [...new Set([...gaps, ...boundary, pages + 1])]
  }

  return Array.from({ length: pages + ahead }, (_, index) => index + 1)
}

async function run(owner: string, further: boolean, shift = 0): Promise<void> {
  const generation = ownerGenerations.get(owner) ?? 0
  const current = () => (ownerGenerations.get(owner) ?? 0) === generation

  if (current()) {
    patch(owner, { error: null, failedOp: null, failures: [], loading: true, progress: null })
  }

  const removalSnapshot = captureSessionTombstoneGenerations()
  let moved = shift

  try {
    if (further) {
      // The recent window closes up when a chat is archived or deleted, and the chat that moved into it is on no
      // older page: bring the window up to date first, or stop here when it cannot be.
      const before = ownerIndex(owner).listed
      await refreshItemIndex()
      const after = ownerIndex(owner).listed
      moved = typeof before === 'number' && typeof after === 'number' ? after - before : 0
      const { error } = ownerIndex(owner)

      if (activeItemIndexOwner() !== owner) {
        return
      }

      if (error) {
        throw error
      }
    }

    const listed = await listOlder(owner, pagesToRead(owner, further, moved), further, !further, generation)

    if (activeItemIndexOwner() !== owner || !current()) {
      return
    }

    if (current()) {
      patch(owner, { chats: reconcile(owner, listed, removalSnapshot) })
    }

    const failures = await readOlder(owner, listed.rows, removalSnapshot, generation)

    if (activeItemIndexOwner() !== owner || !current()) {
      return
    }

    patch(owner, {
      failures,
      // A profile that could not be listed leaves the page unfinished: the next ask lists it again.
      ...(listed.failed.size
        ? { error: new Error([...listed.failed].join(', ')), failedOp: further ? 'load' : 'refresh' }
        : { complete: listed.complete, pages: listed.last })
    })
  } catch (error) {
    if (current()) {
      patch(owner, { error, failedOp: further ? 'load' : 'refresh' })
    }
  } finally {
    if (current()) {
      patch(owner, { loading: false, progress: null })
    }
  }
}

function start(owner: string, further: boolean, shift = 0): Promise<void> {
  const current = running.get(owner)

  if (current) {
    return current
  }

  const next = run(owner, further, shift).finally(() => {
    if (running.get(owner) === next) {
      running.delete(owner)
    }
  })

  running.set(owner, next)

  return next
}

/** Check the recent chats again, then look through the next page of older ones. A page that failed is asked for again, not skipped. */
export function loadOlderItems(): Promise<void> {
  return start(activeItemIndexOwner(), true)
}

/** Check the recent chats, then the older ones already looked through: a chat that left the recent window since
 *  is found among them, and an older chat that could not be read is tried again. */
export async function refreshAllItems(): Promise<void> {
  const owner = activeItemIndexOwner()
  const before = ownerIndex(owner).listed

  await refreshItemIndex()

  // A recent-list failure, whole or from some profiles only, leaves the window partly unknown: sweeping the older
  // pages now could drop a chat that the unread list moved into but the successful older page no longer shows.
  const { error, recentIncomplete } = ownerIndex(owner)

  if (error || recentIncomplete) {
    return
  }

  const shifted = shiftedChats(before, ownerIndex(owner).listed)
  const { pages } = historyOf(owner)

  if (pages > 0 && activeItemIndexOwner() === owner) {
    await start(owner, false, shifted)
  }
}

export function _resetItemHistoryForTests(): void {
  running.clear()
  listedRows.clear()
  ownerGenerations.clear()
  $itemHistory.set({})
}
