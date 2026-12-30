/**
 * THE ITEM INDEX — the images, files and links of an owner's recent chats, shared by the Library
 * and the chat items panel (Figma 1198:10627 "Read me": keep results between visits, check only
 * chats that changed, record items as chats happen).
 *
 * - Owner: a connection (`ownerKeyOf`). Each chat inside is keyed by the connection that owns its
 *   row, its profile and its id, so a chat of another machine or profile never shares an entry.
 * - Kept between visits: each owner's snapshot lives in localStorage
 *   (`hermes:item-index:v1:<owner>`) and paints before any request. Only extracted records are
 *   stored, bounded per chat and per snapshot (item-index-snapshot.ts); at most
 *   {@link MAX_STORED_OWNERS} owners are kept, least recently used dropped first.
 * - Incremental refresh: the session list (one cheap request) carries each chat's `last_active` and
 *   `message_count`; only chats whose pair changed since they were read have their transcript read.
 *   Chats that left the list window (deleted, archived, aged out) leave the index, remembered as
 *   removed so the stored copy a write merges with cannot bring them back.
 * - Live: while a chat streams in this window, its new items enter the index from the gateway
 *   events (`recordChatMessages`), with no transcript read. The chat's marker is left as it was, so
 *   the next refresh still reads that one chat once and the transcript stays the authority.
 * - Windows: a write merges with what another window stored (newest entry per chat wins, a deletion
 *   beats older entries), and a `storage` event from another window is adopted. Storage still
 *   holding exactly what this window last wrote or read is not decoded again: only another
 *   window's write needs a merge.
 */
import { atom } from 'nanostores'

import {
  artifactIdentity,
  type ArtifactLoadFailure,
  type ArtifactRecord,
  artifactSessionTitle,
  collectArtifactsForSession,
  readSessionArtifacts
} from '@/app/artifacts/artifact-utils'
import {
  capChatItems,
  chatKey,
  decodeSnapshot,
  emptySnapshot,
  encodeSnapshot,
  type IndexedChat,
  type ItemIndexSnapshot,
  MAX_CONSECUTIVE_INCREMENTAL_READS,
  MAX_ITEMS_PER_CHAT,
  mergeChatItems,
  mergeSnapshots,
  sessionMarker
} from '@/app/artifacts/item-index-snapshot'
import { getSessionMessages, listAllProfileSessions } from '@/hermes'
import { libraryExcludedSessionSourceIds } from '@/lib/session-source'
import { readJson, readKey, writeJson, writeKey } from '@/lib/storage'
import type { SessionInfo, SessionMessage } from '@/types/hermes'

import { $activeConnectionId } from './connections'
import {
  $removedSessionIds,
  captureSessionTombstoneGenerations,
  tombstoneLifecycleChanged
} from './session-removal'
/** The recent chats the index follows (Figma 1163:17707: "Data: 30 latest chats").
 *  Chat sources only: cron/kanban/one-shot/messaging rows are not conversations
 *  and, being always newest, would fill the window and evict real chats. */
export const INDEXED_CHAT_WINDOW = 30

export const MAX_STORED_OWNERS = 3

const KEY_PREFIX = 'hermes:item-index:v1:'
const OWNERS_KEY = 'hermes:item-index:owners'

/** Writes coalesce: a streaming turn records many items in a burst, so a write waits for a quiet
 *  spell, but never longer than the max wait after the first unsaved change. A hidden or closing
 *  window writes at once. */
const PERSIST_QUIET_MS = 1_000
const PERSIST_MAX_WAIT_MS = 5_000

export const ownerKeyOf = (connectionId: null | string | undefined) => connectionId?.trim() || 'local'

export const activeItemIndexOwner = () => ownerKeyOf($activeConnectionId.get())

export interface OwnerIndex {
  snapshot: ItemIndexSnapshot
  /** A refresh is running for this owner. */
  refreshing: boolean
  /** The last refresh failed before it could check the list (null once one succeeds). */
  error: unknown
  /** Chats the last refresh could not read (their previous items stay). */
  failures: ArtifactLoadFailure[]
}

/** Every owner this window has opened, by owner key. */
export const $itemIndex = atom<Record<string, OwnerIndex>>({})

const storageKey = (owner: string) => `${KEY_PREFIX}${owner}`

function setOwner(owner: string, patch: Partial<OwnerIndex>): void {
  const current = $itemIndex.get()[owner] ?? { snapshot: emptySnapshot(), refreshing: false, error: null, failures: [] }

  $itemIndex.set({ ...$itemIndex.get(), [owner]: { ...current, ...patch } })
}

/** Snapshots read from storage but not yet published, so a render can paint them without
 *  updating the atom mid-render; the next `ownerIndex` call publishes. */
const hydrated = new Map<string, OwnerIndex>()

/** The owner's index for a render: memory, else storage, without publishing. */
export function peekOwnerIndex(owner: string): OwnerIndex {
  const held = $itemIndex.get()[owner] ?? hydrated.get(owner)

  if (held) {
    return held
  }

  const stored = readKey(storageKey(owner))

  lastStored.set(owner, stored)

  const read: OwnerIndex = {
    snapshot: decodeSnapshot(stored),
    refreshing: false,
    error: null,
    failures: []
  }

  hydrated.set(owner, read)

  return read
}

/** The owner's index, loaded from storage (and published) the first time it is asked for. */
export function ownerIndex(owner: string): OwnerIndex {
  installListeners()

  const held = $itemIndex.get()[owner]

  if (held) {
    return held
  }

  const read = peekOwnerIndex(owner)

  hydrated.delete(owner)
  $itemIndex.set({ ...$itemIndex.get(), [owner]: read })

  return read
}

function setSnapshot(owner: string, update: (snapshot: ItemIndexSnapshot) => ItemIndexSnapshot): void {
  const current = ownerIndex(owner).snapshot
  const snapshot = update(current)

  if (snapshot === current) {
    return
  }

  setOwner(owner, { snapshot })
  schedulePersist(owner)
}

// ── Persistence ────────────────────────────────────────────────────────────

interface PendingPersist {
  timer: ReturnType<typeof setTimeout>
  /** When the oldest unsaved change was made (ms). */
  since: number
}

const pendingPersists = new Map<string, PendingPersist>()

/** Per owner, the stored text this window last wrote or read: storage still holding it means no
 *  other window wrote since, so there is nothing to decode and merge. */
const lastStored = new Map<string, null | string>()

function cancelPersist(owner: string): void {
  const pending = pendingPersists.get(owner)

  if (pending) {
    clearTimeout(pending.timer)
    pendingPersists.delete(owner)
  }
}

function schedulePersist(owner: string): void {
  const now = Date.now()
  const since = pendingPersists.get(owner)?.since ?? now
  const delay = Math.max(0, Math.min(PERSIST_QUIET_MS, since + PERSIST_MAX_WAIT_MS - now))

  cancelPersist(owner)
  pendingPersists.set(owner, { since, timer: setTimeout(() => persistOwner(owner), delay) })
}

/** Write every owner's unsaved changes now (the window is hidden or closing). */
function flushPersists(): void {
  for (const owner of [...pendingPersists.keys()]) {
    persistOwner(owner)
  }
}

/** Write the owner's snapshot now, merged with whatever another window stored meanwhile. */
export function persistOwner(owner: string): void {
  cancelPersist(owner)

  const held = $itemIndex.get()[owner]

  if (!held) {
    return
  }

  const key = storageKey(owner)
  const stored = readKey(key)
  const theirs = stored === lastStored.get(owner) ? emptySnapshot() : decodeSnapshot(stored)
  const merged = mergeSnapshots(theirs, held.snapshot, Date.now())
  const encoded = encodeSnapshot(merged)

  if (encoded !== stored) {
    writeKey(key, encoded)
  }

  lastStored.set(owner, encoded)
  setOwner(owner, { snapshot: merged })
  prunePreLiveBaselines(owner)
  touchOwner(owner)
}

/** Most recently used first; owners past {@link MAX_STORED_OWNERS} lose their stored snapshot. */
function touchOwner(owner: string): void {
  const owners = readJson<unknown>(OWNERS_KEY)
  const known = Array.isArray(owners) ? owners.filter((entry): entry is string => typeof entry === 'string') : []
  const next = [owner, ...known.filter(entry => entry !== owner)]

  for (const evicted of next.slice(MAX_STORED_OWNERS)) {
    writeKey(storageKey(evicted), null)
    lastStored.delete(evicted)
  }

  if (next.join('\u0000') !== known.join('\u0000') || next.length > MAX_STORED_OWNERS) {
    writeJson(OWNERS_KEY, next.slice(0, MAX_STORED_OWNERS))
  }
}

/** An owner that can never be dialled again (its connection was removed): drop everything kept. */
export function forgetItemIndexOwner(connectionId: string): void {
  const owner = ownerKeyOf(connectionId)

  cancelPersist(owner)
  writeKey(storageKey(owner), null)
  lastStored.delete(owner)
  hydrated.delete(owner)

  const prefix = `${owner}\u0000`

  for (const key of chatWriteEpochs.keys()) {
    if (key.startsWith(prefix)) {
      chatWriteEpochs.set(key, (chatWriteEpochs.get(key) ?? 0) + 1)
      preLiveConfirmed.delete(key)
      liveWriteEpochs.delete(key)
    }
  }
  for (const key of preLiveConfirmed.keys()) {
    if (key.startsWith(prefix)) {
      preLiveConfirmed.delete(key)
    }
  }
  for (const key of liveWriteEpochs.keys()) {
    if (key.startsWith(prefix)) {
      liveWriteEpochs.delete(key)
    }
  }
  const { [owner]: _forgotten, ...rest } = $itemIndex.get()

  $itemIndex.set(rest)
}

// ── Removal, other windows ─────────────────────────────────────────────────

/** Chats deleted or archived here leave every loaded owner's index at once, remembered so another
 *  window's older copy cannot bring them back. A rolled-back deletion simply re-reads the chat. */
export function removeIndexedChats(sessionIds: Iterable<string>): void {
  const ids = new Set(sessionIds)
  const now = Date.now()

  for (const owner of Object.keys($itemIndex.get())) {
    const { snapshot } = ownerIndex(owner)
    const doomed = Object.values(snapshot.chats).filter(chat => ids.has(chat.sessionId))

    if (!doomed.length) {
      continue
    }

    for (const chat of doomed) {
      chatWriteEpochs.set(chat.key, (chatWriteEpochs.get(chat.key) ?? 0) + 1)
      preLiveConfirmed.delete(chat.key)
      liveWriteEpochs.delete(chat.key)
    }

    setSnapshot(owner, current => {
      const chats = { ...current.chats }
      const removed = { ...current.removed }

      for (const chat of doomed) {
        delete chats[chat.key]
        removed[chat.key] = now
      }

      return { ...current, chats, removed }
    })
  }
}

let listenersInstalled = false

function installListeners(): void {
  if (listenersInstalled || typeof window === 'undefined') {
    return
  }

  listenersInstalled = true

  $removedSessionIds.listen(ids => removeIndexedChats(ids))

  window.addEventListener('storage', event => {
    const owner = event.key?.startsWith(KEY_PREFIX) ? event.key.slice(KEY_PREFIX.length) : null
    const held = owner ? $itemIndex.get()[owner] : undefined

    if (owner) {
      hydrated.delete(owner)
    }

    if (owner && held) {
      setOwner(owner, { snapshot: mergeSnapshots(held.snapshot, decodeSnapshot(event.newValue), Date.now()) })
      prunePreLiveBaselines(owner)
    }
  })

  // Electron can tear the renderer down before a pagehide write lands (see the draft store).
  window.addEventListener('beforeunload', flushPersists)
  window.addEventListener('pagehide', flushPersists)
  document.addEventListener('visibilitychange', () => {
    if (document.visibilityState === 'hidden') {
      flushPersists()
    }
  })
}

// ── Refresh ────────────────────────────────────────────────────────────────

interface SingleFlightOutcome {
  failures: ArtifactLoadFailure[]
  status: 'discarded' | 'failed' | 'written'
}

const inFlight = new Map<string, Promise<void>>()
// Match browser HTTP/1.1 per-origin connection concurrency so a cold Library
// scan overlaps transcript reads across chats without saturating the gateway.
const REFRESH_CONCURRENCY = 6
interface ConfirmedChatBase {
  incrementalReads: number
  indexedCount: number
  items: ArtifactRecord[]
  lastRowId: number
  /** The owning chat entry's `updatedAt` when this baseline was captured: another window's write
   *  replaces the entry (with its own `updatedAt`), so the saved items no longer describe it. */
  version: number
}

const chatReadsInFlight = new Map<string, Promise<SingleFlightOutcome>>()
const chatWriteEpochs = new Map<string, number>()
const liveWriteEpochs = new Map<string, number>()
// Pre-live transcript-backed baseline per chat key so an in-session post-turn
// `ensureChatIndexed` reconciles incrementally from `lastRowId` and still drops
// any unconfirmed live items; cleared on cold reopen so persisted `needsFullRead`
// still reconciles from offset 0 across restarts (#173596).
const preLiveConfirmed = new Map<string, ConfirmedChatBase>()
/** Drop saved baselines for chats another write replaced or dropped, so a stale one can never
 *  resurrect items a newer full read removed. */
function prunePreLiveBaselines(owner: string): void {
  const chats = $itemIndex.get()[owner]?.snapshot.chats

  if (!chats) {
    return
  }

  const prefix = `${owner}\u0000`

  for (const [key, base] of preLiveConfirmed) {
    if (key.startsWith(prefix) && chats[key]?.updatedAt !== base.version) {
      preLiveConfirmed.delete(key)
    }
  }
}

function chatFromRow(owner: string, row: SessionInfo): Pick<IndexedChat, 'connectionId' | 'key' | 'profile'> {
  const connectionId = ownerKeyOf(row.connection_id ?? owner)
  const profile = row.profile || 'default'

  return { connectionId, key: chatKey(connectionId, profile, row.id), profile }
}

/** Read one chat's transcript (incrementally when continuity cursor exists), pinned to its row's connection. */
async function readChat(row: SessionInfo, previous?: Pick<IndexedChat, 'indexedCount' | 'lastRowId'>) {
  const profile = row.profile || 'default'
  const scope = row.connection_id ? { connectionId: row.connection_id, profile } : profile

  return readSessionArtifacts(
    row,
    (session, page) => getSessionMessages(session.id, scope, { ...page, includeCompacted: true, order: 'oldest' }),
    { cursor: previous }
  )
}

const lastActiveMs = (row: SessionInfo) => (row.last_active ?? 0) * 1000

function indexedFromRow(
  owner: string,
  row: SessionInfo,
  items: ArtifactRecord[],
  marker: null | string,
  cursor?: { incrementalReads?: number; indexedCount?: number; lastRowId?: number; needsFullRead?: boolean }
): IndexedChat {
  return {
    ...chatFromRow(owner, row),
    sessionId: row.id,
    title: artifactSessionTitle(row),
    lastActive: lastActiveMs(row),
    marker,
    ...(cursor?.indexedCount !== undefined ? { indexedCount: cursor.indexedCount } : {}),
    ...(cursor?.lastRowId !== undefined ? { lastRowId: cursor.lastRowId } : {}),
    ...(cursor?.incrementalReads ? { incrementalReads: cursor.incrementalReads } : {}),
    ...(cursor?.needsFullRead ? { needsFullRead: true } : {}),
    updatedAt: Date.now(),
    items: capChatItems(items)
  }
}

function parseMarkerPair(marker: null | string | undefined): [number, number] | null {
  if (!marker) {
    return null
  }

  const [lastActiveStr, countStr] = marker.split(':')
  const lastActive = Number(lastActiveStr)
  const count = Number(countStr)

  return Number.isFinite(lastActive) && Number.isFinite(count) ? [lastActive, count] : null
}

function shouldReconcileMarker(candidate: string, held: null | string | undefined): boolean {
  if (!held) {
    return true
  }

  const next = parseMarkerPair(candidate)
  const prev = parseMarkerPair(held)

  if (!next || !prev) {
    return candidate !== held
  }

  return next[0] > prev[0] || (next[0] === prev[0] && next[1] !== prev[1])
}

/** Shared per-conversation single-flight indexing coordinator used by both `ensureChatIndexed`
 *  and `refreshItemIndex`. Prevents overlapping walks for the same chat, applies incremental
 *  tail reads when append-only continuity holds, and prevents stale or deleted writes. */
async function indexChatSingleFlight(
  owner: string,
  row: SessionInfo,
  options: { reconcileFull?: boolean } = {}
): Promise<SingleFlightOutcome> {
  if (!row.connection_id && activeItemIndexOwner() !== owner) {
    return { failures: [], status: 'discarded' }
  }

  const reconcileFull = Boolean(options.reconcileFull)
  const key = chatFromRow(owner, row).key
  const marker = sessionMarker(row)

  if ($removedSessionIds.get().has(row.id)) {
    return { failures: [], status: 'discarded' }
  }

  const heldBeforeRead = ownerIndex(owner).snapshot.chats[key]

  if (!reconcileFull && heldBeforeRead?.marker === marker && !heldBeforeRead.needsFullRead) {
    return { failures: [], status: 'written' }
  }

  const existingRun = chatReadsInFlight.get(key)

  if (existingRun) {
    const outcome = await existingRun
    const settled = ownerIndex(owner).snapshot.chats[key]
    const settledMarker = settled?.marker

    // Re-check once the shared run settles: only reconcile if a write actually landed
    // and our row advances (or rewinds at the same timestamp) past what landed, or a
    // quiet-chat full reconciliation still has outstanding incremental reads. Never
    // retry after a connection-switch or deletion discard.
    if (outcome.status === 'written' && !$removedSessionIds.get().has(row.id)) {
      if (settledMarker !== marker && shouldReconcileMarker(marker, settledMarker)) {
        return indexChatSingleFlight(owner, row)
      }

      if (reconcileFull && ((settled?.incrementalReads ?? 0) > 0 || settled?.needsFullRead)) {
        return indexChatSingleFlight(owner, row, { reconcileFull: true })
      }
    }

    return outcome
  }

  const readStartedAt = Date.now()
  const readEpoch = (chatWriteEpochs.get(key) ?? 0) + 1
  chatWriteEpochs.set(key, readEpoch)
  const readLiveEpoch = liveWriteEpochs.get(key) ?? 0
  const removalSnapshot = captureSessionTombstoneGenerations()

  const heldSnapshot = ownerIndex(owner).snapshot.chats[key]
  const preLiveBase = preLiveBaseFor(key, heldSnapshot, reconcileFull)
  const cursorBefore = preLiveBase
    ? { indexedCount: preLiveBase.indexedCount, lastRowId: preLiveBase.lastRowId }
    : incrementalCursorFor(heldSnapshot, reconcileFull)
  const run = (async (): Promise<SingleFlightOutcome> => {
    const result = await readChat(row, cursorBefore)

    if (result.failures.length) {
      return { failures: result.failures, status: 'failed' }
    }

    if (shouldDiscardInFlightRead({ key, owner, readEpoch, removalSnapshot, row })) {
      return { failures: [], status: 'discarded' }
    }

    return commitSingleFlightResult({
      key,
      marker,
      owner,
      preLiveBase,
      readLiveEpoch,
      readStartedAt,
      result,
      row
    })
  })().finally(() => {
    if (chatReadsInFlight.get(key) === run) {
      chatReadsInFlight.delete(key)
    }
  })

  chatReadsInFlight.set(key, run)

  return run
}

function preLiveBaseFor(
  key: string,
  heldBefore: IndexedChat | undefined,
  reconcileFull: boolean
): ConfirmedChatBase | undefined {
  if (reconcileFull || !heldBefore?.needsFullRead || heldBefore.items.length >= MAX_ITEMS_PER_CHAT) {
    return undefined
  }

  const base = preLiveConfirmed.get(key)

  return base && base.version === heldBefore.updatedAt && base.incrementalReads < MAX_CONSECUTIVE_INCREMENTAL_READS
    ? base
    : undefined
}

function incrementalCursorFor(
  heldBefore: IndexedChat | undefined,
  reconcileFull: boolean
): { indexedCount: number; lastRowId: number } | undefined {
  if (
    reconcileFull ||
    !heldBefore ||
    heldBefore.marker === null ||
    // At the cap a tail merge and a full read disagree: a new row repeating an older path the cap
    // already discarded looks new to `mergeChatItems`, displacing a file the full scan still keeps.
    heldBefore.items.length >= MAX_ITEMS_PER_CHAT ||
    heldBefore.indexedCount === undefined ||
    heldBefore.lastRowId === undefined ||
    (heldBefore.incrementalReads ?? 0) >= MAX_CONSECUTIVE_INCREMENTAL_READS ||
    heldBefore.needsFullRead
  ) {
    return undefined
  }

  return { indexedCount: heldBefore.indexedCount, lastRowId: heldBefore.lastRowId }
}

function shouldDiscardInFlightRead(args: {
  key: string
  owner: string
  readEpoch: number
  removalSnapshot: ReturnType<typeof captureSessionTombstoneGenerations>
  row: SessionInfo
}): boolean {
  const { key, owner, readEpoch, removalSnapshot, row } = args

  return (
    (!row.connection_id && activeItemIndexOwner() !== owner) ||
    $removedSessionIds.get().has(row.id) ||
    tombstoneLifecycleChanged(removalSnapshot, [row.id]) ||
    chatWriteEpochs.get(key) !== readEpoch
  )
}

function resolveCommittedItems(
  held: IndexedChat | undefined,
  sourceItems: ArtifactRecord[] | undefined,
  title: string,
  result: Awaited<ReturnType<typeof readChat>>
): ArtifactRecord[] {
  if (!result.incremental || !held || !sourceItems) {
    return result.artifacts
  }

  // Items merged from a saved baseline can carry the chat's previous title; restore the current one.
  const retitled = sourceItems.some(item => item.sessionTitle !== title)
    ? sourceItems.map(item => ({ ...item, sessionTitle: title }))
    : sourceItems

  return mergeChatItems(retitled, result.artifacts)
}

function buildCommittedChat(args: {
  held: IndexedChat | undefined
  key: string
  marker: string
  owner: string
  preLiveBase?: ConfirmedChatBase
  readLiveEpoch: number
  result: Awaited<ReturnType<typeof readChat>>
  row: SessionInfo
}): IndexedChat {
  const { held, key, marker, owner, preLiveBase, readLiveEpoch, result, row } = args
  const liveLandedDuringRead = (liveWriteEpochs.get(key) ?? 0) !== readLiveEpoch
  // Another window can replace the chat while this read is in flight: the baseline then belongs to
  // the entry it was captured against, not the one now held.
  const baseApplies = Boolean(preLiveBase && preLiveBase.version === held?.updatedAt)
  const usePreLive = Boolean(baseApplies && result.incremental && !liveLandedDuringRead)
  const items = resolveCommittedItems(
    held,
    usePreLive ? preLiveBase?.items : held?.items,
    artifactSessionTitle(row),
    result
  )
  const missingHeldCursor = !baseApplies && (held?.indexedCount === undefined || held?.lastRowId === undefined)
  const baseCursorInvalidated = result.incremental && Boolean(held) && (liveLandedDuringRead || missingHeldCursor)

  if (!baseCursorInvalidated) {
    preLiveConfirmed.delete(key)
  }

  const prevIncrementalReads = (baseApplies ? preLiveBase?.incrementalReads : held?.incrementalReads) ?? 0
  const cursor = baseCursorInvalidated
    ? { needsFullRead: true }
    : {
        incrementalReads: result.incremental && held ? prevIncrementalReads + 1 : 0,
        indexedCount: result.indexedCount,
        lastRowId: result.lastRowId
      }
  const chat = indexedFromRow(owner, row, items, marker, cursor)

  if (baseCursorInvalidated) {
    const saved = preLiveConfirmed.get(key)

    // A live write keeps the saved anchor, but the tail read that landed still counts toward the
    // periodic full reconciliation so repeated interruptions cannot postpone it indefinitely.
    if (saved) {
      saved.incrementalReads += 1
      saved.version = chat.updatedAt
    }
  }

  return chat
}

function commitSingleFlightResult(args: {
  key: string
  marker: string
  owner: string
  preLiveBase?: ConfirmedChatBase
  readLiveEpoch: number
  readStartedAt: number
  result: Awaited<ReturnType<typeof readChat>>
  row: SessionInfo
}): SingleFlightOutcome {
  const { key, marker, owner, preLiveBase, readLiveEpoch, readStartedAt, result, row } = args
  let discarded = false

  setSnapshot(owner, current => {
    if ((current.removed[key] ?? -1) >= readStartedAt) {
      discarded = true
      return current
    }

    const held = current.chats[key]

    // Never commit an incremental tail delta as a complete chat if the base entry vanished mid-read.
    if (result.incremental && !held) {
      discarded = true
      return current
    }

    const chat = buildCommittedChat({
      held,
      key,
      marker,
      owner,
      preLiveBase,
      readLiveEpoch,
      result,
      row
    })

    return { ...current, chats: { ...current.chats, [chat.key]: chat } }
  })

  return discarded ? { failures: [], status: 'discarded' } : { failures: [], status: 'written' }
}
/** Profiles the list could not read this time keep their chats rather than losing them. */
function failedProfiles(errors: undefined | Array<{ profile: string }>): Set<string> {
  return new Set((errors ?? []).map(error => error.profile || 'default'))
}

async function runRefresh(owner: string): Promise<void> {
  const stillOwner = () => activeItemIndexOwner() === owner

  setOwner(owner, { refreshing: true })

  try {
    const list = await listAllProfileSessions(INDEXED_CHAT_WINDOW, 1, 'exclude', 'recent', 'all', {
      excludeSources: libraryExcludedSessionSourceIds()
    })

    if (!stillOwner()) {
      return
    }

    const rows = list.sessions
    const listed = new Set(rows.map(row => chatFromRow(owner, row).key))
    const keep = failedProfiles(list.errors)

    // Drop what left the window; carry each listed chat's title and activity; queue changed chats.
    setSnapshot(owner, current => {
      const chats: Record<string, IndexedChat> = {}
      const removed = { ...current.removed }
      const now = Date.now()

      for (const chat of Object.values(current.chats)) {
        if (listed.has(chat.key) || keep.has(chat.profile)) {
          chats[chat.key] = chat
        } else {
          removed[chat.key] = now
        }
      }

      for (const row of rows) {
        const key = chatFromRow(owner, row).key
        const held = chats[key]
        const title = artifactSessionTitle(row)

        if (held && (held.title !== title || held.lastActive !== lastActiveMs(row))) {
          const carried: IndexedChat = {
            ...held,
            title,
            lastActive: lastActiveMs(row),
            items: held.items.map(item => ({ ...item, sessionTitle: title })),
            updatedAt: Date.now()
          }

          chats[key] = carried

          // Carrying this window's own row title/activity is not another window's replacement.
          const savedBase = preLiveConfirmed.get(key)

          if (savedBase) {
            savedBase.version = carried.updatedAt
          }
        }
      }

      return { ...current, chats, removed, checkedAt: now }
    })
    prunePreLiveBaselines(owner)

    const stale = rows.filter(row => {
      const held = ownerIndex(owner).snapshot.chats[chatFromRow(owner, row).key]

      return (
        held?.marker !== sessionMarker(row) || (held?.incrementalReads ?? 0) > 0 || held?.needsFullRead === true
      )
    })

    const failures: ArtifactLoadFailure[] = []
    let nextIndex = 0
    let aborted = false

    const worker = async (): Promise<void> => {
      while (nextIndex < stale.length) {
        // A switch of machine mid-refresh stops reading: later reads would dial the new one.
        if (!stillOwner()) {
          aborted = true

          return
        }

        const row = stale[nextIndex++]!
        const held = ownerIndex(owner).snapshot.chats[chatFromRow(owner, row).key]
        const reconcileFull =
          held?.marker === sessionMarker(row) && ((held.incrementalReads ?? 0) > 0 || held.needsFullRead === true)
        const outcome = await indexChatSingleFlight(owner, row, { reconcileFull })

        if (!stillOwner()) {
          aborted = true

          return
        }

        failures.push(...outcome.failures)
      }
    }

    const workers = Math.min(REFRESH_CONCURRENCY, stale.length)
    await Promise.all(Array.from({ length: workers }, () => worker()))

    if (aborted) {
      return
    }

    setOwner(owner, { error: null, failures })
  } catch (error) {
    setOwner(owner, { error })
  } finally {
    setOwner(owner, { refreshing: false })
  }
}

/** Bring the active owner's index up to date, reading only chats that changed. Concurrent calls
 *  share one run. */
export function refreshItemIndex(): Promise<void> {
  const owner = activeItemIndexOwner()

  ownerIndex(owner)

  const running = inFlight.get(owner)

  if (running) {
    return running
  }

  const run = runRefresh(owner).finally(() => inFlight.delete(owner))

  inFlight.set(owner, run)

  return run
}

/** Index one chat now (the items panel opened on a chat outside the Library's window, or one the
 *  index has not read yet) into `owner`'s index. A no-op when its marker is current. */
export async function ensureChatIndexed(row: SessionInfo, owner = activeItemIndexOwner()): Promise<boolean> {
  const outcome = await indexChatSingleFlight(owner, row)

  return outcome.status !== 'failed'
}

// ── Live recording ─────────────────────────────────────────────────────────

export interface LiveChatRef {
  connectionId: string
  profile: string
  sessionId: string
  title?: string
}

/** Records the streamed messages of a chat into its owner's index (no transcript read). The chat's
 *  entry is found by id first, so a profile the event could not name still lands on its row. */
export function recordChatMessages(chat: LiveChatRef, messages: SessionMessage[]): void {
  const owner = ownerKeyOf(chat.connectionId)
  const chats = ownerIndex(owner).snapshot.chats

  const held =
    Object.values(chats).find(entry => entry.sessionId === chat.sessionId && entry.connectionId === owner) ?? null

  const profile = held?.profile ?? (chat.profile || 'default')
  const title = held?.title ?? chat.title ?? ''
  const nowSeconds = Date.now() / 1000

  const session = {
    id: chat.sessionId,
    profile,
    title,
    last_active: nowSeconds,
    started_at: nowSeconds
  } as SessionInfo

  const items = collectArtifactsForSession(session, messages)

  if (!items.length) {
    return
  }
  const liveKey = held?.key ?? chatKey(owner, profile, chat.sessionId)

  liveWriteEpochs.set(liveKey, (liveWriteEpochs.get(liveKey) ?? 0) + 1)

  setSnapshot(owner, current => {
    const key = liveKey
    const base = current.chats[key]
    // Invalidate any persisted row position so a cold reopen still reconciles from offset 0 (#173596),
    // while `preLiveConfirmed` lets an in-session post-turn read reconcile incrementally from `lastRowId`
    // and drop any unconfirmed live items without rescanning from row 0.
    const next: IndexedChat = base
      ? {
          ...base,
          incrementalReads: undefined,
          indexedCount: undefined,
          lastRowId: undefined,
          needsFullRead: true,
          items: mergeChatItems(base.items, items),
          lastActive: Date.now(),
          updatedAt: Date.now()
        }
      : {
          key,
          sessionId: chat.sessionId,
          profile,
          connectionId: owner,
          title: artifactSessionTitle(session),
          lastActive: Date.now(),
          marker: null,
          updatedAt: Date.now(),
          items: capChatItems(items)
        }

    const saved = preLiveConfirmed.get(key)

    if (saved) {
      // This window's own live writes only move the entry version; the saved anchor stays put.
      saved.version = next.updatedAt
    } else if (
      base &&
      base.marker !== null &&
      base.indexedCount !== undefined &&
      base.lastRowId !== undefined &&
      !base.needsFullRead
    ) {
      preLiveConfirmed.set(key, {
        incrementalReads: base.incrementalReads ?? 0,
        indexedCount: base.indexedCount,
        items: base.items,
        lastRowId: base.lastRowId,
        version: next.updatedAt
      })
    }

    return { ...current, chats: { ...current.chats, [key]: next } }
  })
}

// ── Reads ──────────────────────────────────────────────────────────────────

/** Every item of the owner's indexed chats, newest first, one row per file or link: a file the agent
 *  made in one chat and named again in another lists once, at its newest mention. */
export function ownerItems(snapshot: ItemIndexSnapshot): ArtifactRecord[] {
  const seen = new Set<string>()

  return Object.values(snapshot.chats)
    .flatMap(chat =>
      chat.items.map(item => {
        const identity = artifactIdentity(item.value)

        // The same path on two machines is two files; a web address is one page everywhere.
        return { item, key: /^(?:https?|data):/i.test(identity) ? identity : `${chat.connectionId}\n${identity}` }
      })
    )
    .sort((left, right) => right.item.timestamp - left.item.timestamp)
    .filter(({ key }) => {
      const fresh = !seen.has(key)

      seen.add(key)

      return fresh
    })
    .map(({ item }) => item)
}

export function _resetItemIndexForTests(): void {
  for (const owner of [...pendingPersists.keys()]) {
    cancelPersist(owner)
  }

  lastStored.clear()
  inFlight.clear()
  chatReadsInFlight.clear()
  chatWriteEpochs.clear()
  liveWriteEpochs.clear()
  preLiveConfirmed.clear()
  hydrated.clear()
  $itemIndex.set({})
}
