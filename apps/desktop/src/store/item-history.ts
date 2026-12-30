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
import {
  activeItemIndexOwner,
  chatFromRow,
  failedProfiles,
  INDEXED_CHAT_WINDOW,
  indexedFromRow,
  ownerIndex,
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
  /** Older chats whose items could not be read. */
  failures: ArtifactLoadFailure[]
}

export const EMPTY_HISTORY: ItemHistory = {
  chats: {},
  pages: 0,
  complete: false,
  progress: null,
  loading: false,
  error: null,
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

/** What each listed page last answered with, by owner: a page checked again after a deletion drops the chats it no
 *  longer names, while a list that only grew moved them to another page. */
const pageAnswers = new Map<string, Map<number, { keys: Set<string>; total: number }>>()

const answersOf = (owner: string): Map<number, { keys: Set<string>; total: number }> => {
  const held = pageAnswers.get(owner)

  if (held) {
    return held
  }

  const answers = new Map<number, { keys: Set<string>; total: number }>()
  pageAnswers.set(owner, answers)

  return answers
}

const historyOf = (owner: string) => $itemHistory.get()[owner] ?? EMPTY_HISTORY

function patch(owner: string, change: Partial<ItemHistory>): void {
  $itemHistory.set({ ...$itemHistory.get(), [owner]: { ...historyOf(owner), ...change } })
}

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
}

/** Lists *pages* (1-based, past the recent window) and, when *further*, keeps going until a chat not held yet
 *  shows up. With several connected machines the window holds the newest chats of each, so a page can repeat
 *  it: the next page is asked instead. */
async function listOlder(owner: string, pages: readonly number[], further: boolean): Promise<OlderRows> {
  const rows = rowsOf(owner)
  const found: OlderRows = { complete: false, failed: new Set(), last: pages.at(-1) ?? 0, rows }
  const held = { ...historyOf(owner).chats, ...ownerIndex(owner).snapshot.chats }
  let added = false

  const ask = async (page: number) => {
    const offset = page * INDEXED_CHAT_WINDOW

    const list = await listAllProfileSessions(
      INDEXED_CHAT_WINDOW,
      1,
      'exclude',
      'recent',
      'all',
      { excludeSources: libraryExcludedSessionSourceIds() },
      offset
    )

    const answers = answersOf(owner)
    const previous = answers.get(page)
    const current = new Set<string>()
    const total = list.total ?? 0

    for (const row of list.sessions) {
      const key = chatFromRow(owner, row).key

      current.add(key)
      rows.set(key, row)
      added ||= !(key in held)
    }

    answers.set(page, { keys: current, total })

    // A list that did not grow only shifts later chats into this page, so a chat it no longer names was deleted.
    // A grown list may have pushed chats to a page not checked here: they stay until their page is checked.
    if (previous && total <= previous.total) {
      for (const key of previous.keys) {
        if (!current.has(key) && ![...answers.values()].some(answer => answer.keys.has(key))) {
          rows.delete(key)
        }
      }
    }

    failedProfiles(list.errors).forEach(profile => found.failed.add(profile))
    found.complete = offset + INDEXED_CHAT_WINDOW >= total
    found.last = page
  }

  for (const page of pages) {
    if (found.complete) {
      break
    }

    await ask(page)
  }

  while (further && !found.complete && !added) {
    await ask(found.last + 1)
  }

  return found
}

/** Reads the listed chats this window does not hold as they are now, publishing each as it lands. */
async function readOlder(
  owner: string,
  rows: Map<string, SessionInfo>,
  removalSnapshot: SessionTombstoneGenerationSnapshot
): Promise<ArtifactLoadFailure[]> {
  const recent = ownerIndex(owner).snapshot.chats
  const held = historyOf(owner).chats

  const unread = [...rows].filter(
    ([key, row]) => recent[key]?.marker !== sessionMarker(row) && held[key]?.marker !== sessionMarker(row)
  )

  const failures: ArtifactLoadFailure[] = []
  let next = 0
  let done = 0

  patch(owner, { progress: { done, total: unread.length } })

  const worker = async () => {
    // A switch of machine stops the reads: a row without its own connection would dial the new one.
    while (next < unread.length && activeItemIndexOwner() === owner) {
      const [key, row] = unread[next++]!

      if (removedSince(removalSnapshot, row)) {
        continue
      }

      const read = await readChatItems(row, () => activeItemIndexOwner() === owner)

      if (activeItemIndexOwner() !== owner) {
        return
      }

      done += 1
      failures.push(...read.failures)

      const chat = read.failures.length ? null : indexedFromRow(owner, row, read.artifacts, sessionMarker(row))
      const keep = chat && !removedSince(removalSnapshot, row)

      patch(owner, {
        progress: { done, total: unread.length },
        ...(keep ? { chats: { ...historyOf(owner).chats, [key]: chat } } : {})
      })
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

/** The pages this ask lists: the next one for a load more, or the page beside the recent window and the last one
 *  for a refresh, plus the pages chats pushed out of the recent window landed on. */
function pagesToRead(owner: string, further: boolean, shifted: number): number[] {
  const { pages } = historyOf(owner)
  const lead = Array.from({ length: Math.ceil(shifted / INDEXED_CHAT_WINDOW) }, (_, index) => index + 1)

  if (further) {
    return [...new Set([...lead.filter(page => page <= pages + 1), pages + 1])]
  }

  return [...new Set([...lead, 1, pages])]
}

async function run(owner: string, further: boolean, shift = 0): Promise<void> {
  patch(owner, { error: null, failures: [], loading: true, progress: null })

  const removalSnapshot = captureSessionTombstoneGenerations()
  let shifted = shift

  try {
    if (further) {
      // The recent window closes up when a chat is archived or deleted, and the chat that moved into it is on no
      // older page: bring the window up to date first, or stop here when it cannot be.
      const before = ownerIndex(owner).listed
      await refreshItemIndex()
      shifted = shiftedChats(before, ownerIndex(owner).listed)
      const { error } = ownerIndex(owner)

      if (activeItemIndexOwner() !== owner) {
        return
      }

      if (error) {
        throw error
      }
    }

    const listed = await listOlder(owner, pagesToRead(owner, further, shifted), further)

    if (activeItemIndexOwner() !== owner) {
      return
    }

    patch(owner, { chats: reconcile(owner, listed, removalSnapshot) })
    const failures = await readOlder(owner, listed.rows, removalSnapshot)

    if (activeItemIndexOwner() !== owner) {
      return
    }

    patch(owner, {
      failures,
      // A profile that could not be listed leaves the page unfinished: the next ask lists it again.
      ...(listed.failed.size
        ? { error: new Error([...listed.failed].join(', ')) }
        : { complete: listed.complete, pages: listed.last })
    })
  } catch (error) {
    patch(owner, { error })
  } finally {
    patch(owner, { loading: false, progress: null })
  }
}

function start(owner: string, further: boolean, shift = 0): Promise<void> {
  const current = running.get(owner)

  if (current) {
    return current
  }

  const next = run(owner, further, shift).finally(() => running.delete(owner))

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

  const shifted = shiftedChats(before, ownerIndex(owner).listed)
  const { pages } = historyOf(owner)

  if (pages > 0 && activeItemIndexOwner() === owner) {
    await start(owner, false, shifted)
  }
}

export function _resetItemHistoryForTests(): void {
  running.clear()
  listedRows.clear()
  pageAnswers.clear()
  $itemHistory.set({})
}
