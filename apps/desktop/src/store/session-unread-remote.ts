/**
 * Persisted unread flag sync (backend read-state watermark via
 * PATCH /api/sessions/{id} → the store's sessions.set_read).
 *
 * The sidebar's dot is fed by TWO sources (see session-dot-state.ts): the
 * runtime "turn finished in background" marker ($unreadFinishedSessionIds,
 * transient) and the backend's derived `unread` key (last_read_at watermark
 * vs last_active — survives restarts and is visible to every surface). This
 * module owns the WRITE side of the persisted flag: the row-level
 * "Mark as unread"/"Mark as read" toggle and the automatic clear when a
 * session is opened. The read side lives in session-dot-state.ts.
 *
 * Optimistic, then honest (AGENTS.md): paint the row immediately, PATCH the
 * backend, roll back visibly on failure. A list page already in flight when
 * we PATCH can land after the ack carrying the OLD value — the write guard
 * lets our value outrank that stale page briefly (#74570 pattern, same as
 * session-pin-sync.ts).
 *
 * NOTE: import cycle with ./session is inert — both modules only touch each
 * other's exports inside function bodies, never at module evaluation time.
 */
import { atom, map } from 'nanostores'

import { getApiRequestConnection } from '@/api/client'
import { type SessionInfo, setSessionUnreadRemote } from '@/hermes'
import { isMessagingSource } from '@/lib/session-source'

import { changeNoticeConnectionMatches } from './change-notice-keys'
import { nextDeltaFenceTick } from './delta-refresh-watermarks'
import { onPeerChange, tellPeers } from './peer-windows'
import { ownerLookupSessionRows, sessionMatchesStoredId, setCronSessions, setMessagingSessions, setSessions } from './session'

export const UNREAD_WRITE_GUARD_MS = 10_000

/** id -> the value we wrote and when. Guarded rows outrank list pages. */
type UnreadWrite = { at: number; value: boolean; pending?: boolean; owner?: string; savedAt?: number; fromPeer?: boolean }
export const $unreadWriteGuard = atom<Map<string, UnreadWrite>>(new Map())

/** What the mounted chat lists show. A project's older chat is in none of the loaded slices. */
export const $listedRows = map<Record<string, readonly SessionInfo[]>>({})

const listedRows = (): SessionInfo[] => Object.values($listedRows.get()).flat()

/** Chats no list shows whose read the gateway still tracks, by the plugin that knows them (a bot's own
 *  chat, from the Bots roster). Opening one, or a reply landing while it is on screen, records the read
 *  as for a listed chat; Mark all as read leaves them alone, as it does every chat the sidebar omits. */
export const $hiddenChatRows = map<Record<string, readonly SessionInfo[]>>({})

const hiddenChatRows = (): SessionInfo[] => Object.values($hiddenChatRows.get()).flat()

/** One hidden chat's backend read state: the id it is opened under, the other ids it is known by,
 *  its owner, and the gateway's `unread` and `last_read_at` for it. */
export interface HiddenChatRead {
  id: string
  otherIds?: readonly string[]
  profile: string
  connectionId?: string
  unread: boolean
  lastReadAt: null | number
  messageCount: number
}

const hiddenChatRow = (chat: HiddenChatRead): SessionInfo => ({
  ...(chat.connectionId && { connection_id: chat.connectionId }),
  _lineage_ids: [...(chat.otherIds ?? [])],
  ended_at: null,
  hidden: true,
  id: chat.id,
  input_tokens: 0,
  is_active: false,
  last_active: 0,
  last_read_at: chat.lastReadAt,
  message_count: chat.messageCount,
  model: null,
  output_tokens: 0,
  preview: null,
  profile: chat.profile,
  source: null,
  started_at: 0,
  title: null,
  tool_call_count: 0,
  unread: chat.unread
})

/** Replace what *source* knows about its hidden chats; an empty list forgets them. */
export function setHiddenChatReadRows(source: string, chats: readonly HiddenChatRead[]): void {
  $hiddenChatRows.setKey(source, chats.length ? chats.map(hiddenChatRow) : undefined)
}

const ownerOf = (row: SessionInfo) => ({
  connectionId: row.connection_id || getApiRequestConnection(),
  profile: row.profile || 'default'
})

const ownerKey = (row: SessionInfo) => {
  const { connectionId, profile } = ownerOf(row)

  return JSON.stringify([connectionId, profile])
}

export function guardedUnread(row: SessionInfo, entry?: UnreadWrite): boolean {
  return entry && (!entry.owner || entry.owner === ownerKey(row)) && (entry.pending || Date.now() - entry.at < UNREAD_WRITE_GUARD_MS)
    ? entry.value
    : row.unread === true
}

// Keep clicks responsive but send writes for one conversation in order. Each settled
// request hands the next one its last confirmed value, including on rejection.
const saving = new Map<string, Promise<boolean>>()

function rowFor(storedId: string, owned: (row: SessionInfo) => boolean = () => true) {
  // Messaging rows (telegram, …) live outside recents — resolve across every
  // slice or their unread toggle silently no-ops (#126732).
  const matches = (row: SessionInfo) => row.id === storedId && owned(row)

  return (
    // A hidden chat is in no list; its only other copy is the stub an open leaves, older than the
    // roster page. A tab can name it by any id it had (its registry root, an id from before a reset).
    hiddenChatRows().find(row => sessionMatchesStoredId(row, storedId) && owned(row)) ??
    ownerLookupSessionRows().find(matches) ??
    listedRows().find(matches)
  )
}

/** The watermark a write leaves on the row, until a page brings the gateway's own. */
function writtenReadAt(row: SessionInfo, unread: boolean): SessionInfo['last_read_at'] {
  if (row.last_read_at === undefined) {
    return undefined
  }

  return unread ? 0 : row.last_read_at || Date.now() / 1000
}

function patchUnread(row: SessionInfo, unread: boolean, owner: string, readAt = writtenReadAt(row, unread)): void {
  const patch = (rows: SessionInfo[]) => {
    const index = rows.findIndex(r => r.id === row.id && ownerKey(r) === owner)

    return index < 0 || (rows[index].unread === unread && rows[index].last_read_at === readAt)
      ? rows
      : rows.with(index, { ...rows[index], unread, ...(readAt !== undefined && { last_read_at: readAt }) })
  }

  setSessions(patch)
  setMessagingSessions(patch)
  setCronSessions(patch)
}

/** Toggle the persisted unread flag: optimistic row update, then PATCH, then
 *  roll back visibly if the write fails. No-op for runtime-only sessions (a
 *  brand-new chat with no persisted row yet — there is nothing to flag). */
export async function markSessionUnread(target: string | SessionInfo, unread: boolean): Promise<void> {
  // A Portal search or project row need not be in recents. Keep its exact write route.
  const row = typeof target === 'string' ? rowFor(target) : target

  if (!row) {
    return
  }

  const storedId = row.id
  const route = ownerKey(row)
  // A row without a connection is on the window's own, which can change during the save.
  const savedOn = ownerOf(row)
  const key = JSON.stringify([route, storedId])
  const previous = saving.get(key)
  const settled = Promise.withResolvers<boolean>()
  saving.set(key, settled.promise)
  const guard = new Map($unreadWriteGuard.get())
  const initial = guardedUnread(row, guard.get(storedId))
  let confirmed = initial
  const entry: UnreadWrite = { at: Date.now(), value: unread, owner: route, pending: true }
  guard.set(storedId, entry)
  $unreadWriteGuard.set(guard)

  patchUnread(row, unread, route)

  try {
    // A row listed from another gateway names its owner: the write must go
    // there, not to the window's connection, whose backend may lack the profile.
    const owner = typeof target !== 'string' || row.connection_id?.trim()
      ? { connectionId: row.connection_id || undefined, profile: row.profile || 'default' }
      : row.profile

    await setSessionUnreadRemote(storedId, unread, owner, previous)
    confirmed = unread
    // Only a subsequent list page can confirm the write, not our own optimistic patch.
    if ($unreadWriteGuard.get().get(storedId) === entry) {
      // A refresh may have replaced the optimistic row while the request was in flight.
      patchUnread(row, unread, route)
      entry.savedAt = nextDeltaFenceTick()
      entry.pending = false
      entry.at = Date.now()
      tellPeers({ ...savedOn, id: storedId, kind: 'read', unread })
    }
  } catch (err) {
    confirmed = previous ? await previous : initial

    if ($unreadWriteGuard.get().get(storedId) !== entry) {
      throw err
    }

    // Roll back visibly: the backend kept the old value.
    const guard2 = new Map($unreadWriteGuard.get())
    guard2.delete(storedId)
    $unreadWriteGuard.set(guard2)
    patchUnread(row, confirmed, route, confirmed === initial ? row.last_read_at : writtenReadAt(row, confirmed))
    throw err
  } finally {
    settled.resolve(confirmed)

    if (saving.get(key) === settled.promise) {
      saving.delete(key)
    }
  }
}

/** Another window saved a read mark. Shown at once, and kept over a list page read before it. The next page wins,
 *  also when it says otherwise: a reply may have landed since. */
onPeerChange('read', ({ connectionId, id, profile, unread }) => {
  const guard = new Map($unreadWriteGuard.get())

  const row = [...ownerLookupSessionRows(), ...listedRows()].find(candidate => {
    const owner = ownerOf(candidate)

    return (
      candidate.id === id && owner.profile === profile && changeNoticeConnectionMatches(owner.connectionId, connectionId)
    )
  })

  // This window's own click, still being saved, is the newer one.
  if (!row || guard.get(id)?.pending) {
    return
  }

  const owner = ownerKey(row)
  guard.set(id, { at: Date.now(), fromPeer: true, owner, savedAt: nextDeltaFenceTick(), value: unread })
  $unreadWriteGuard.set(guard)
  // A new read time also retires what this window noted itself (session-unread.ts).
  patchUnread(row, unread, owner, unread ? 0 : Date.now() / 1000)
})

/** A chat no device has opened yet has no watermark, so the gateway cannot tell the others it was read
 *  (#171466). Messaging chats stay untracked: they are read on their own platform. */
const neverTracked = (row: SessionInfo) => row.last_read_at === null && !isMessagingSource(row.source)

/** Opening a session records the read on its gateway (auto-mark-read).
 *  Best-effort: a failed PATCH is healed by the next honest refresh. */
export async function clearUnreadOnOpen(storedId: string, owned?: (row: SessionInfo) => boolean): Promise<void> {
  const row = rowFor(storedId, owned)

  if (row && (guardedUnread(row, $unreadWriteGuard.get().get(row.id)) || neverTracked(row))) {
    await stampRead(row)
  }
}

let onOpen: (storedId: string) => void = storedId => void clearUnreadOnOpen(storedId)

/** A chat was selected. Read at once, unless this window waits for its transcript to show. */
export const readOpenedChat = (storedId: string): void => onOpen(storedId)

/** open-chat-read.ts takes the reads over here: `session` importing it would be a load cycle. */
export function holdOpenReads(open: (storedId: string) => void): void {
  onOpen = open
}

/** The state each row was last stamped at. A refused write, or a page older than the write, brings the
 *  same state back and must not be answered with another write. */
const stamped = new Map<string, string>()
const stampKey = (row: SessionInfo) => JSON.stringify([ownerKey(row), row.id])
const stampState = (row: SessionInfo) => `${row.last_read_at}:${row.message_count}`

/** A reply landed in the chat the user is looking at: move the watermark past it, or the other devices
 *  show it unread. A chat marked unread by hand (watermark 0) stays so until it is opened again. */
export function keepOpenChatRead(isOpen: (row: SessionInfo) => boolean): void {
  const seen = new Set<string>()

  // A hidden chat's roster row is newer than the stub its open left in the loaded rows.
  for (const row of [...hiddenChatRows(), ...ownerLookupSessionRows(), ...listedRows()]) {
    const key = stampKey(row)

    // A list's own copy can be older than the loaded row.
    if (seen.has(key)) {
      continue
    }

    seen.add(key)
    const behind = (row.unread === true && (row.last_read_at ?? 0) > 0) || neverTracked(row)
    const write = $unreadWriteGuard.get().get(row.id)

    if (behind && !write?.pending && !write?.value && stamped.get(key) !== stampState(row) && isOpen(row)) {
      void stampRead(row)
    }
  }
}

async function stampRead(row: SessionInfo): Promise<void> {
  stamped.set(stampKey(row), stampState(row))

  try {
    // A connection-less row routes by its profile, as an id does.
    await markSessionUnread(rowFor(row.id) === row ? row.id : row, false)
  } catch {
    // Ignore: the dot simply returns until a refresh reconciles.
  }
}

/** Only a real page started after the save can confirm it. The local stores also
 * publish optimistic edits, including clones made by a pin or rename. */
export function confirmUnreadWrites(rows: readonly SessionInfo[] | undefined, startedAt: number): void {
  const guard = $unreadWriteGuard.get()
  let next: Map<string, UnreadWrite> | undefined

  for (const [id, entry] of guard) {
    if (entry.pending || startedAt <= (entry.savedAt ?? 0)) {
      continue
    }

    const row = rows?.find(r => r.id === id && (!entry.owner || entry.owner === ownerKey(r)))

    if (Date.now() - entry.at >= UNREAD_WRITE_GUARD_MS || (row && (entry.fromPeer || row.unread === entry.value))) {
      next ??= new Map(guard)
      next.delete(id)
    }
  }

  if (next) {
    $unreadWriteGuard.set(next)
  }
}
