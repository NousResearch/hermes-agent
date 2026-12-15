import { atom } from 'nanostores'

import { observeCanonicalAdmissions } from '@/api/canonical-protocol'
import { getSessionMessages } from '@/api/sessions'
import { Codecs, persistentAtom } from '@/lib/persisted'
import { isMessagingSource } from '@/lib/session-source'
import { stableArray } from '@/lib/stable-array'
import { readKey } from '@/lib/storage'
import { $activeGatewayProfile, normalizeProfileKey } from '@/store/profile'
import type { SessionInfo } from '@/types/hermes'

import { $projectTree } from './project-tree'
import {
  $cronSessions,
  $lastReadAtBySessionId,
  $markAllReadVersion,
  $messages,
  $messagingSessions,
  $selectedStoredSessionId,
  $sessions,
  $unlistedSessionOwnerRows,
  $unreadFinishedSessionIds,
  getSessionOwnerHint,
  getSessionOwnerHints,
  sessionMatchesStoredId,
  sessionPinId
} from './session'
import { $focusedSessionIsTile, $focusedStoredSessionId } from './session-focus'
import type { SessionOwnerRoute, SessionOwnerScope } from './session-request-router'
// Cycle (session-states imports this module): read these only inside functions.
import { $focusedSessionState, $sessionTiles } from './session-states'
import { pageHonorsLatestOrder } from './transcript-tail'
import { isBrowserWindow, isSecondaryWindow } from './windows'

/**
 * PERSISTED UNREAD ("finished — unread" green dot) — the durable layer under
 * the transient `$unreadFinishedSessionIds` atom, ported from the webui's
 * proven design (sessions.js: viewed-count watermarks + completion markers).
 *
 * Two persisted records, both bucketed BY PROFILE and then keyed by the
 * DURABLE lineage id (sessionPinId) so state survives auto-compression's
 * session-id rotation — same durable-id rule as `$sessionColorOverrides`:
 *
 *  1. SEEN WATERMARKS — the message_count last acknowledged for a session
 *     (set when the user opens it, kept current while it stays on screen, and
 *     seeded on FIRST SIGHT of an unknown session so a fresh install doesn't
 *     paint every row green). A row whose live `message_count` exceeds its
 *     watermark is unread — this is what reconstructs the green dot for a
 *     session that finished while the app was CLOSED, which the live
 *     busy→idle edge in session-states.ts can never replay after a restart.
 *
 *  2. EXPLICIT MARKERS — the live busy→idle edge, persisted. Covers the gap
 *     where a turn finishes in the background but the sidebar list hasn't
 *     refreshed its message_count yet (and any completion that adds no
 *     stored messages), so a restart right after a finish keeps the dot.
 *
 * PROFILE SCOPING is not optional: session ids are caller-supplied and each
 * remote-profile backend is its own namespace, so two profiles can hold the
 * same id — and the lists routinely mix profiles (cron/messaging are ALWAYS
 * cross-profile, `$sessions` is too in all-profiles mode). Unscoped keys let
 * one profile's watermark/marker paint (or silence) another's row. The bucket
 * is always the ROW's own `profile` (normalizeProfileKey, absent → "default"),
 * never the live gateway's. Only an id with NO loaded row has no profile to
 * read: it uses the caller's `profileHint` when there is one (a permanently
 * hidden session, e.g. a Bot Mode canonical chat, is never listed and can
 * belong to a profile the gateway isn't homed on), else `$activeGatewayProfile`
 * — the only place a live busy→idle edge can come from.
 *
 * Both records are BOUNDED: markers cap per profile (oldest evicted),
 * watermarks cap in total (unlisted, unmarked entries dropped first), and
 * deleting/archiving a session drops its entries outright via
 * {@link forgetSessionUnread}.
 *
 * Scope of watermark-based unread: chat + cron rows. Messaging rows get their
 * message_count bumped by inbound human messages, so count-over-watermark
 * would paint "finished — unread" on every new inbound text; they keep only
 * the explicit live-edge markers (now persisted across restarts too).
 */

/** profile key → durable id → last acknowledged message_count. */
type SeenCounts = Record<string, Record<string, number>>

/** profile key → durable ids flagged by the live busy→idle edge. */
type Markers = Record<string, string[]>

/** Profile keys are opaque strings, so a marker record has no prototype: a
 *  profile named `__proto__` or `constructor` is just another bucket. */
const markerRecord = (from?: Markers): Markers => Object.assign(Object.create(null) as Markers, from)

const isPlainRecord = (value: unknown): value is Record<string, unknown> =>
  Boolean(value) && typeof value === 'object' && !Array.isArray(value)

export const $sessionSeenCounts = persistentAtom<SeenCounts>(
  'hermes.desktop.sessionSeenCounts',
  {},
  Codecs.json(sanitizeSeenCounts)
)

export const $unreadFinishedMarkers = persistentAtom<Markers>(
  'hermes.desktop.unreadFinishedSessions',
  markerRecord(),
  Codecs.json(sanitizeMarkers)
)

// Also the migration: a pre-profile-scoping flat record (durable id → number)
// has non-object values, so it drops wholesale rather than mis-attributing
// every id to a profile named after it. Dropped watermarks reseed on next
// sight, which reads as "not unread" — the safe default.
function sanitizeSeenCounts(value: unknown): SeenCounts {
  if (!isPlainRecord(value)) {
    return {}
  }

  const next: SeenCounts = {}

  for (const [profile, bucket] of Object.entries(value)) {
    if (!isPlainRecord(bucket)) {
      continue
    }

    const counts = Object.fromEntries(
      Object.entries(bucket).filter(
        (entry): entry is [string, number] => typeof entry[1] === 'number' && Number.isFinite(entry[1])
      )
    )

    if (Object.keys(counts).length) {
      next[profile] = counts
    }
  }

  return next
}

// Same story for markers: the legacy flat shape was a bare string[], which is
// not an object of arrays, so it decodes to {}.
function sanitizeMarkers(value: unknown): Markers {
  if (!isPlainRecord(value)) {
    return markerRecord()
  }

  const next = markerRecord()

  for (const [profile, bucket] of Object.entries(value)) {
    if (!Array.isArray(bucket)) {
      continue
    }

    const ids = bucket.filter((id): id is string => typeof id === 'string' && id.length > 0)

    if (ids.length) {
      next[profile] = ids
    }
  }

  return next
}

// Watermarks accrete one entry per session ever seen; keep the record bounded.
// Past the cap, entries for sessions no longer in any loaded list (and not
// explicitly marked) are dropped — a pruned session reseeds on next sight,
// which reads as "not unread", the safe default.
const SEEN_COUNTS_CAP = 2000

// Markers only matter while their session still exists, and a marker whose
// session is gone is invisible (nothing paints it) but immortal — deletes we
// never observed (another client, a wiped backend) would accrete forever. Cap
// per profile and evict oldest-first: the freshest finishes are the ones the
// user still cares about.
const MARKERS_CAP = 200

const rowsFor = (lists: readonly SessionInfo[][]): SessionInfo[] => lists.flat()

const isSelected = (row: SessionInfo, selected: null | string): boolean =>
  Boolean(selected && sessionMatchesStoredId(row, selected))

/** The sessions on screen: the primary selection plus the focused tab. A tab is never the
 *  selection, so keying on the selection alone let a focused tab's own new messages paint
 *  it unread on every list refresh (the live busy-to-idle edge already keys on focus). */
const onScreenIds = (): string[] =>
  [...new Set([$selectedStoredSessionId.get(), $focusedStoredSessionId.get()])].filter((id): id is string =>
    Boolean(id)
  )

const isOnScreen = (row: SessionInfo, ids: readonly string[]): boolean => ids.some(id => isSelected(row, id))

/** The focused tab's own owner profile, when *id* is that tab and it names one: a same-id
 *  session in another profile must not be acked in its place. */
function focusedTileOwner(id: string): null | string {
  if (!$focusedSessionIsTile.get() || $focusedStoredSessionId.get() !== id) {
    return null
  }

  const tile = $sessionTiles.get().find(t => t.storedSessionId === id)
  const owner = (tile?.ownerRoute?.targetProfile || tile?.ownerRoute?.profile || tile?.ownerProfile || '').trim()

  return owner ? normalizeProfileKey(owner) : null
}

/** The persistence bucket a row belongs to — its OWN profile, never the live
 *  gateway's (the lists are routinely cross-profile). */
const profileKeyForRow = (row: SessionInfo): string => normalizeProfileKey(row.profile)

/** The row a bare stored id refers to. Ids are caller-supplied and each
 *  profile's backend is its own namespace, so two profiles can hold the same
 *  id; a tie breaks toward the live gateway, since both opening a session and
 *  running one swap the gateway onto that session's profile. */
function resolveLoadedRow(storedSessionId: string): SessionInfo | undefined {
  const matches = rowsFor([$sessions.get(), $cronSessions.get(), $messagingSessions.get()]).filter(row =>
    sessionMatchesStoredId(row, storedSessionId)
  )

  if (matches.length < 2) {
    return matches[0]
  }

  const gateway = normalizeProfileKey($activeGatewayProfile.get())

  return matches.find(row => profileKeyForRow(row) === gateway) ?? matches[0]
}

/** Bucket for a stored id with NO loaded row. The live gateway's profile is
 *  the right answer for anything born of a live turn, but a permanently
 *  hidden session (a Bot Mode canonical chat) is never in any list and can
 *  belong to a profile the gateway isn't homed on — those callers pass the
 *  owning profile they already know. */
const unlistedProfile = (hint?: null | string): string =>
  normalizeProfileKey((hint ?? '').trim() || $activeGatewayProfile.get())

/** Bucket for an unlisted stored id when acking without a loaded list row:
 *  explicit hint wins; else an unambiguous `$unlistedSessionOwnerRows` entry
 *  (e.g. a hidden Bot Chat restored on reload); else the live gateway's. */
function unlistedOwnerProfile(storedSessionId: string, hint?: null | string): string {
  const explicit = (hint ?? '').trim()

  if (explicit) {
    return normalizeProfileKey(explicit)
  }

  const matches = $unlistedSessionOwnerRows.get().filter(row => sessionMatchesStoredId(row, storedSessionId))

  if (matches.length === 1 && matches[0].profile) {
    return profileKeyForRow(matches[0])
  }

  return unlistedProfile()
}

/** Owning profile for a bare selected stored id during list refresh:
 *  - a single recorded owner hint wins (e.g. beta's hidden Bot Chat colliding
 *    with alpha's loaded row);
 *  - multiple owner hints (or unlisted + loaded rows in distinct profiles)
 *    fail closed with `null` so refresh never guesses and erases alpha's gap;
 *  - zero hints falls back to the loaded row's profile, else the live gateway. */
function resolveSelectedOwnerProfile(storedSessionId: string): null | string {
  const hints = getSessionOwnerHints(storedSessionId)

  if (hints.length > 1) {
    return null
  }

  const hinted = (hints[0]?.targetProfile || hints[0]?.profile || '').trim()

  if (hinted) {
    return normalizeProfileKey(hinted)
  }

  const unlisted = $unlistedSessionOwnerRows.get().filter(row => sessionMatchesStoredId(row, storedSessionId))
  const loaded = resolveLoadedRow(storedSessionId)

  if (unlisted.length > 0 && loaded) {
    const loadedProfile = profileKeyForRow(loaded)

    if (unlisted.some(row => row.profile && profileKeyForRow(row) !== loadedProfile)) {
      return null
    }
  }

  return loaded ? profileKeyForRow(loaded) : unlistedProfile()
}

/** Write a profile's marker bucket, dropping the key when it empties so we
 *  don't persist a graveyard of `[]`. */
function setMarkerBucket(profile: string, ids: readonly string[]): void {
  const markers = $unreadFinishedMarkers.get()
  const next = markerRecord(markers)

  if (ids.length) {
    next[profile] = [...ids]
  } else {
    delete next[profile]
  }

  $unreadFinishedMarkers.set(next)
}

/** Admission ids of turns this Desktop submitted, oldest first, until their
 *  stamped completion consumes them. Per turn, never per session; bounded so ids
 *  of turns that never complete here cannot accumulate. */
const desktopAdmissions = new Set<string>()
const DESKTOP_ADMISSIONS_CAP = 256

/** Desktop's own submit was admitted as `admissionId`: that turn's completion is the user's. */
export function noteDesktopAdmission(admissionId: string | undefined): void {
  if (!admissionId) {
    return
  }

  desktopAdmissions.add(admissionId)
  trimOldest(desktopAdmissions)
}

/** A messaging turn Desktop submitted has completed (`admissionId`, the owner's
 *  stamp on its `message.complete`): mark it unread unless it is on screen. The
 *  busy-to-idle edge never lights messaging sessions; this stamped completion is
 *  the one place their unread is decided, so no settle path can misattribute it. */
export function lightDesktopMessagingCompletion(
  storedSessionId: string,
  admissionId: string | undefined,
  focused: boolean,
  profile?: string,
  completedAt = Date.now()
) {
  if (!admissionId) {
    return
  }

  if (!desktopAdmissions.delete(admissionId)) {
    // Its receipt may still be in flight: keep the completion until the admission is noted.
    earlyCompletions.set(admissionId, { storedSessionId, focused, profile, completedAt })
    trimOldest(earlyCompletions)

    return
  }

  // A held completion the user has since read (opened, even if left again) is already seen.
  if (($lastReadAtBySessionId.get()[storedSessionId] ?? -1) >= completedAt) {
    return
  }

  // The delivering socket's profile, when it names one, picks the row: another profile's same-id
  // session must not decide this completion. The row's own id is marked, so a compressed
  // conversation's listed segment paints at once.
  const row = resolveOwnedRow(storedSessionId, profile)

  // Written for the resolved row directly: a bare id would be re-resolved, and another profile's
  // same-id row can win that tie-break.
  if (row && !focused && isMessagingSource(row.source)) {
    writeUnread(row.id, profileKeyForRow(row), sessionPinId(row))
  }
}

/** The one unread write: the transient dot for `transientId`, plus `durableId`'s marker in
 *  `profile`'s bucket. */
function writeUnread(transientId: string, profile: string, durableId: string) {
  const current = $unreadFinishedSessionIds.get()

  if (!current.includes(transientId)) {
    $unreadFinishedSessionIds.set([...current, transientId])
  }

  const bucket = $unreadFinishedMarkers.get()[profile] ?? []

  if (bucket.includes(durableId)) {
    return
  }

  const next = [...bucket, durableId]

  setMarkerBucket(profile, next.length > MARKERS_CAP ? next.slice(next.length - MARKERS_CAP) : next)
}

/** Stamped completions that arrived before their admission was noted, keyed by admission. Every
 *  completion lands here first; a turn this Desktop never sent (a chat or CLI turn) never gets its
 *  admission noted, so its entry is expected to stay unmatched until the cap evicts it. */
const earlyCompletions = new Map<
  string,
  { storedSessionId: string; focused: boolean; profile?: string; completedAt: number }
>()

function trimOldest(entries: Set<string> | Map<string, unknown>) {
  for (const oldest of entries.keys()) {
    if (entries.size <= DESKTOP_ADMISSIONS_CAP) {
      break
    }

    entries.delete(oldest)
  }
}

// A turn will run for a queued or started admission; a deduplicated or lost one starts none.
observeCanonicalAdmissions((admissionId, status) => {
  if (status !== 'queued' && status !== 'started') {
    return
  }

  noteDesktopAdmission(admissionId)
  const early = earlyCompletions.get(admissionId)

  if (early) {
    earlyCompletions.delete(admissionId)
    lightDesktopMessagingCompletion(early.storedSessionId, admissionId, early.focused, early.profile, early.completedAt)
  }
})

/** The row of a known owner profile; with no owner, the bare-id tie-break. */
function resolveOwnedRow(storedSessionId: string, profile?: string): SessionInfo | undefined {
  return profile
    ? rowsFor([$sessions.get(), $cronSessions.get(), $messagingSessions.get()]).find(
        r => sessionMatchesStoredId(r, storedSessionId) && profileKeyForRow(r) === normalizeProfileKey(profile)
      )
    : resolveLoadedRow(storedSessionId)
}

/** A project-tree row for *storedSessionId* in *profile*'s bucket, else the live gateway's (as the
 *  live-source lookup): the tree mixes profiles, and an unhinted completion comes from the live gateway. */
function projectTreeRow(storedSessionId: string, profile?: string): SessionInfo | undefined {
  const owner = normalizeProfileKey(profile ?? $activeGatewayProfile.get())

  return $projectTree
    .get()
    .flatMap(project => [
      ...(project.previewSessions ?? []),
      ...(project.shelfSessions ?? []),
      ...project.repos.flatMap(repo => repo.groups.flatMap(group => group.sessions))
    ])
    .find(row => sessionMatchesStoredId(row, storedSessionId) && profileKeyForRow(row) === owner)
}

/** Sources the live poll reported, by profile and stored id: a messaging turn can settle before its row
 *  loads, and another profile's same-id session is a different session. */
const liveSources = new Map<string, string>()

const liveSourceKey = (profile: null | string | undefined, storedSessionId: string) =>
  `${normalizeProfileKey(profile)}\n${storedSessionId}`

/** `profile`'s `session.active_list` named `storedSessionId`'s source. */
export function noteLiveSessionSource(
  storedSessionId: string,
  source: null | string | undefined,
  profile: null | string | undefined
) {
  if (source) {
    liveSources.set(liveSourceKey(profile, storedSessionId), source)
    trimOldest(liveSources)
  }
}

/** A messaging conversation delivers its completion to its own platform; a
 *  Desktop observer is not an unread recipient of it at the busy-to-idle edge. Looks in every loaded
 *  slice, the project tree included: it lists messaging rows and is the only loaded copy of one older
 *  than the messaging page. */
export function isMessagingCompletion(storedSessionId: string, profile?: string): boolean {
  const row = resolveOwnedRow(storedSessionId, profile) ?? projectTreeRow(storedSessionId, profile)
  const polled = liveSources.get(liveSourceKey(profile ?? $activeGatewayProfile.get(), storedSessionId))

  return isMessagingSource(row ? row.source : polled)
}

// A hidden chat can have the same profile AND stored id on different
// gateways. Qualify only the marker, never a route or a session request.
const OWNER_MARKER = '\u0000owner:'

export function ownerUnreadId(id: string, profile: string, connectionId: string) {
  return OWNER_MARKER + JSON.stringify([connectionId, profile, id])
}

interface BotChatUnreadOwner {
  connectionId: string
  profile: string
  alias: string
  id: string
  tip?: string
  focused: boolean
  onStart: () => void
  consumePolledFinish: () => boolean
  onRead: () => void
  onRotate: (tip: string) => void
}

// Hidden chats have no session-list row to map a runtime tip back to its
// durable root. This window's current roster is for unread identity only.
export const $botChatUnreadOwners = atom<readonly BotChatUnreadOwner[]>([])
const liveFinishes = new Set<string>()

export function setBotChatUnreadOwners(owners: readonly BotChatUnreadOwner[]) {
  $botChatUnreadOwners.set(owners)
  if (!owners.length) {
    liveFinishes.clear()
  }
}

interface BotChatTip {
  connectionId?: string
  id: string
  profile: string
}

// A paginated transcript may never contain the entire session. Even a
// short one can omit folded rows counted by the multiplexed roster.
// Compare the painted reply with one fresh row from the owning gateway.
async function latestReply({ connectionId, id, profile }: BotChatTip) {
  if (!connectionId) {
    return
  }

  const page = await getSessionMessages(
    id,
    { connectionId, profile },
    { limit: 1, order: 'latest', includeCompacted: true },
    { passive: true }
  ).catch(() => null)
  if (!page || page.session_id !== id || (page.profile && page.profile !== profile) || !pageHonorsLatestOrder(page)) {
    return
  }

  const row = page.messages.at(-1)
  if (row?.role === 'assistant' && (!row.session_id || row.session_id === id)) {
    // The gateway's own line for a turn that produced nothing is stored as the assistant's.
    const said = row.display_kind === 'failed_turn' ? '' : (row.display_content ?? row.content ?? '')

    return { id: row.row_id ?? row.id, text: String(said).trim() }
  }
}

/** Bot Chats, by unread marker, holding a reply the user has not opened: their gateway said the turn is over and
 *  the last stored message is the reply. A marker alone does not say so: a turn stopped before any output lights
 *  one too, and so does a prompt still waiting for approval. Goes with the marker. */
export const $unseenBotReplies = atom<Readonly<Record<string, true>>>({})

export async function noteUnseenBotReply(owner: BotChatTip, chatId: string) {
  const marker = ownerUnreadId(chatId, owner.profile, owner.connectionId ?? '')
  const marked = () => $unreadFinishedMarkers.get()[owner.profile]?.includes(marker)

  if (marked() && (await latestReply(owner).catch(() => undefined))?.text && marked()) {
    $unseenBotReplies.set({ ...$unseenBotReplies.get(), [marker]: true })
  }
}

$unreadFinishedMarkers.listen(markers => {
  const held = Object.keys($unseenBotReplies.get())
  const kept = held.filter(marker => Object.values(markers).some(ids => ids.includes(marker)))

  if (kept.length !== held.length) {
    $unseenBotReplies.set(Object.fromEntries(kept.map(marker => [marker, true])))
  }
})

// A main-surface refresh arms a resume, it doesn't await it. Either REST
// or the resume can paint first, even before the status response arrives.
export function waitForBotChatReply(owner: BotChatTip, count: number, focused: () => boolean, timeoutMs: number) {
  const id = $focusedStoredSessionId.get()
  const tile = $focusedSessionIsTile.get()
  const messages = () => (tile ? $focusedSessionState.get()?.messages : $messages.get())

  return new Promise<boolean>(resolve => {
    let latest: number | undefined
    let done = false
    const finish = (painted: boolean) => {
      done = true
      clearTimeout(timer)
      stopFocus()
      stopPaint()
      resolve(painted)
    }
    const check = () => {
      if ($focusedStoredSessionId.get() !== id || $focusedSessionIsTile.get() !== tile || !focused()) {
        finish(false)

        return
      }

      const rows = messages()
      const reply = rows?.at(-1)
      if (!rows || reply?.role !== 'assistant' || reply.pending || reply.durableComplete === false) {
        return
      }

      // A different tail alone could be an intermediate reply. Count the
      // folded tool rows too; when coverage is uncertain, keep the notice.
      if ((latest != null && latest === reply.rowId) || rows.reduce((n, row) => n + (row.serverRowSpan ?? 1), 0) >= count) {
        finish(true)
      }
    }
    const timer = setTimeout(() => finish(false), timeoutMs)
    const stopFocus = $focusedStoredSessionId.listen(check)
    const stopPaint = tile ? $focusedSessionState.listen(check) : $messages.listen(check)
    check()
    if (!done) {
      void latestReply(owner).then(reply => {
        if (!done && reply?.id != null) {
          latest = reply.id
          check()
        }
      })
    }
  })
}

// Only live finishes can be dismissed before the roster has counted the reply.
function ackLiveFinish(marker: string) {
  if (liveFinishes.delete(marker)) {
    $botChatUnreadOwners.get().find(chat => ownerUnreadId(chat.id, chat.profile, chat.connectionId) === marker)?.onRead()
  }
}

export function botChatUnreadOwner(id: string, owner: SessionOwnerScope) {
  const route = owner ?? getSessionOwnerHint(id)
  if (!route || typeof route === 'string') {
    return undefined
  }

  const profile = route.targetProfile || route.profile

  return $botChatUnreadOwners.get().find(
    chat =>
      chat.connectionId === route.connectionId &&
      (chat.profile === profile || chat.alias === profile) &&
      (chat.id === id || chat.tip === id)
  )
}

export function beginBotChatTurn(storedId: string, owner: SessionOwnerScope) {
  botChatUnreadOwner(storedId, owner)?.onStart()
}

/** A runtime can compress and finish before the roster learns its new tip. */
export function rotateBotChatUnread(previous: string, next: string, owner: SessionOwnerScope) {
  if (owner && typeof owner !== 'string') {
    botChatUnreadOwner(previous, owner)?.onRotate(next)
  }
}

/** Both the live finish and a reconnect confirmation use the same identity as the roster poll. */
export function lightUnreadCompletion(storedId: string, owner: SessionOwnerScope) {
  const chat = botChatUnreadOwner(storedId, owner)
  if (chat) {
    if (chat.consumePolledFinish()) {
      return
    }

    // A namesake in focus is not a read. The roster checks both the root and the current tip.
    if (chat.focused) {
      chat.onRead()
    } else {
      const marker = ownerUnreadId(chat.id, chat.profile, chat.connectionId)
      liveFinishes.add(marker)
      writeUnread(marker, chat.profile, marker)
    }

    return
  }

  // With no listed row the socket-proven owner keeps a background profile's
  // finish out of the active profile's bucket (#91710).
  const profileHint = typeof owner === 'string' ? owner : owner?.profile?.trim() || undefined

  // FOCUSED, not selected: a tile is never the primary selection.
  if (storedId === $focusedStoredSessionId.get() || isMessagingCompletion(storedId, profileHint)) {
    return
  }

  // A re-assert of a completion already read must not re-arm the dot.
  const lastReadAt = $lastReadAtBySessionId.get()[storedId] ?? -1
  if (Date.now() > lastReadAt) {
    markSessionUnreadFinished(storedId, profileHint)
  }
}

// Undefined means a legacy bare id. A malformed scoped marker must never
// fall back to owner inference, even when only one gateway is connected.
function markerConnection(profile: string, id: string): null | string | undefined {
  if (!id.startsWith(OWNER_MARKER)) {
    return undefined
  }

  try {
    const parts: unknown = JSON.parse(id.slice(OWNER_MARKER.length))
    if (
      Array.isArray(parts) &&
      parts.length === 3 &&
      parts[1] === profile &&
      parts.every(part => typeof part === 'string' && part.trim())
    ) {
      return parts[0]
    }
  } catch {
    return null
  }

  return null
}

export function splitUnreadMarkers(profile: string, ids: readonly string[]) {
  const bare: string[] = []
  const connections: string[] = []

  for (const id of ids) {
    const connection = markerConnection(profile, id)
    if (connection === undefined) {
      bare.push(id)
    } else if (connection) {
      connections.push(connection)
    }
  }

  return { bare, connections }
}

function ackOwnerMarkers() {
  for (const [profile, ids] of Object.entries($unreadFinishedMarkers.get())) {
    const kept = ids.filter(id => !id.startsWith(OWNER_MARKER))
    if (kept.length !== ids.length) {
      ids.forEach(ackLiveFinish)
      setMarkerBucket(profile, kept)
    }
  }
}

/** UNREAD WRITER — the live busy→idle edge (session-states.ts) and any surface
 *  that learns out-of-band that a session produced something the user hasn't
 *  seen. Flags the transient atom (immediate paint) AND persists the marker so
 *  the dot survives a restart. The marker lands in the row's own profile; with
 *  no loaded row it lands in `profileHint`'s, falling back to the active
 *  gateway's — the only place a live edge can come from. */
export function markSessionUnreadFinished(
  storedSessionId: string,
  profileHint?: null | string,
  connectionId?: string
): void {
  if (connectionId && profileHint) {
    const id = ownerUnreadId(storedSessionId, profileHint, connectionId)
    // The roster has counted this reply. Dismissing the dot must not
    // sample (or forgive on timeout) the next, still-unseen turn.
    liveFinishes.delete(id)
    writeUnread(id, profileHint, id)

    return
  }

  const hint = (profileHint ?? '').trim() || undefined
  const row = resolveOwnedRow(storedSessionId, hint)

  writeUnread(
    storedSessionId,
    row ? profileKeyForRow(row) : unlistedProfile(hint),
    row ? sessionPinId(row) : storedSessionId
  )
}

/** ACK — the user opened (or is looking at) this session: watermark := its
 *  current message_count, and any explicit marker is retired. */
function ackSessionRow(row: SessionInfo): void {
  const profile = profileKeyForRow(row)
  const durableId = sessionPinId(row)

  if (Number.isFinite(row.message_count)) {
    const seen = $sessionSeenCounts.get()
    const bucket = seen[profile]

    if (bucket?.[durableId] !== row.message_count) {
      $sessionSeenCounts.set({ ...seen, [profile]: { ...bucket, [durableId]: row.message_count } })
    }
  }

  const markers = $unreadFinishedMarkers.get()[profile]

  if (!markers) {
    return
  }

  const next = markers.filter(id => id !== durableId && !sessionMatchesStoredId(row, id))

  if (next.length !== markers.length) {
    setMarkerBucket(profile, next)
  }
}

/** Clear persisted unread for a stored id even when its row isn't loaded —
 *  the marker alone can be retired; the watermark needs the row's count. With
 *  no row there is no profile to read, so we retire it from `profileHint`'s
 *  bucket, falling back to the active gateway's (the profile whose sessions
 *  you can actually be opening); other profiles' identically-named ids stay
 *  untouched. Pass the hint whenever the caller knows the owner — a hidden
 *  session can be opened without the gateway ever moving onto its profile,
 *  which would otherwise ack a bucket that never held the marker. */
export function ackStoredSessionId(
  storedSessionId: null | string,
  profileHint?: null | string,
  connectionId?: string
): void {
  if (!storedSessionId) {
    return
  }

  if (connectionId && profileHint) {
    storedSessionId = ownerUnreadId(storedSessionId, profileHint, connectionId)
  }

  const hint = (profileHint ?? '').trim() || undefined
  const row = connectionId && hint ? undefined : resolveOwnedRow(storedSessionId, hint)

  if (row) {
    ackSessionRow(row)

    return
  }

  const profile = unlistedOwnerProfile(storedSessionId, hint)
  const markers = $unreadFinishedMarkers.get()[profile]

  if (markers) {
    const next = markers.filter(id => id !== storedSessionId)

    if (next.length !== markers.length) {
      ackLiveFinish(storedSessionId)
      setMarkerBucket(profile, next)
    }
  }

  // Drop the transient dot for an unlisted (e.g. hidden Bot Chat) id once no
  // profile still holds a marker for it — opening a compressed Bot Chat clears
  // the live tip via markSessionRead, leaving its durable registry id stranded
  // in $unreadFinishedSessionIds otherwise.
  const stillMarked = Object.values($unreadFinishedMarkers.get()).some(ids => ids.includes(storedSessionId))

  if (!stillMarked) {
    const current = $unreadFinishedSessionIds.get()

    if (current.includes(storedSessionId)) {
      $unreadFinishedSessionIds.set(current.filter(id => id !== storedSessionId))
    }
  }
}

type OwnerHintTarget =
  | null
  | string
  | undefined
  | {
      ownerProfile?: string
      ownerRoute?: { connectionId?: string; profile?: string; targetProfile?: string }
    }

/** Ack from a selection/focus/tile listener: explicit owner wins, a single
 *  recorded owner hint wins, and ambiguous multi-owner hints fail closed so an
 *  unscoped listener never acknowledges another profile's loaded row. */
export function ackSessionWithOwnerHints(storedSessionId: null | string, explicitOwner?: OwnerHintTarget): void {
  if (!storedSessionId) {
    return
  }

  const rawOwner =
    typeof explicitOwner === 'string'
      ? explicitOwner
      : explicitOwner?.ownerRoute?.targetProfile || explicitOwner?.ownerRoute?.profile || explicitOwner?.ownerProfile
  const owner = (rawOwner ?? '').trim()

  if (owner) {
    if (typeof explicitOwner === 'object' && explicitOwner?.ownerRoute?.connectionId) {
      ackStoredSessionId(storedSessionId, owner, explicitOwner.ownerRoute.connectionId)
    }
    ackStoredSessionId(storedSessionId, owner)

    return
  }

  const hints = getSessionOwnerHints(storedSessionId)

  if (hints.length > 1) {
    return
  }

  const profile = hints[0]?.targetProfile || hints[0]?.profile
  if (hints[0]?.connectionId) {
    ackStoredSessionId(storedSessionId, profile, hints[0].connectionId)
  }
  ackStoredSessionId(storedSessionId, profile)
}

export interface AckAllSessionsReadOptions {
  /** When true (Portal shell, where the sidebar spans every profile), also
   *  clear unlisted persisted markers in profiles with no loaded rows (e.g. a
   *  hidden agent whose only conversation is its hidden Bot Chat). */
  includeUnloadedProfiles?: boolean
}

/** Sidebar "Mark all as read" — ack every LOADED row (watermark := its current
 *  count, markers retired) and retire hidden-session markers in loaded
 *  profiles (plus the active gateway's) so the persisted layer doesn't repaint
 *  dots the user just dismissed. Collapsed/unloaded profiles keep their state
 *  unless `includeUnloadedProfiles` is set by a shell that spans all profiles. */
export function ackAllSessionsRead({ includeUnloadedProfiles = false }: AckAllSessionsReadOptions = {}): void {
  const loaded = rowsFor([$sessions.get(), $cronSessions.get(), $messagingSessions.get()])
  const loadedProfiles = new Set<string>([normalizeProfileKey($activeGatewayProfile.get())])

  // One action must publish complete records. Calling ackSessionRow in this
  // loop would copy, encode and persist every earlier count for each row.
  const batch = seenCountBatch()

  for (const row of loaded) {
    const profile = profileKeyForRow(row)
    const id = sessionPinId(row)

    loadedProfiles.add(profile)
    if (Number.isFinite(row.message_count) && batch.bucketFor(profile)?.[id] !== row.message_count) {
      batch.write(profile, id, row.message_count)
    }
  }

  const next = batch.snapshot()

  if (next) {
    $sessionSeenCounts.set(next)
  }

  // Loaded profiles lose even their hidden markers, so no per-row matching is needed.
  const markers = $unreadFinishedMarkers.get()
  const remaining = markerRecord(markers)
  let changed = false

  for (const profile of Object.keys(markers)) {
    if (includeUnloadedProfiles || (loadedProfiles.has(profile) && markers[profile]?.length)) {
      delete remaining[profile]
      changed = true
    }
  }

  if (changed) {
    $unreadFinishedMarkers.set(remaining)
  }
}

/** Profile deletion can succeed even when the last roster had no chat ids. */
export function forgetBotChatUnread(profile: string, connectionId: string) {
  const markers = $unreadFinishedMarkers.get()[profile] ?? []
  const ids = [...markers, ...$unreadFinishedSessionIds.get()].filter(id => markerConnection(profile, id) === connectionId)
  for (const id of ids) {
    liveFinishes.delete(id)
  }
  forgetSessionUnread(ids, profile)
}

/** DELETE/ARCHIVE CLEANUP — the session is gone from the user's world, so its
 *  watermark and marker are dead weight. Drops every candidate id (stored id,
 *  live id, lineage root) from both persisted records in `profile`'s bucket
 *  and from the transient atom. Same-id sessions in other profiles survive. */
export function forgetSessionUnread(candidateIds: readonly (null | string | undefined)[], profile?: null | string): void {
  const ids = new Set(candidateIds.filter((id): id is string => Boolean(id)))

  if (!ids.size) {
    return
  }

  const key = normalizeProfileKey(profile)
  const seen = $sessionSeenCounts.get()
  const counts = seen[key]

  if (counts) {
    const kept = Object.fromEntries(Object.entries(counts).filter(([id]) => !ids.has(id)))

    if (Object.keys(kept).length !== Object.keys(counts).length) {
      const next = { ...seen }

      if (Object.keys(kept).length) {
        next[key] = kept
      } else {
        delete next[key]
      }

      $sessionSeenCounts.set(next)
    }
  }

  const markers = $unreadFinishedMarkers.get()[key]

  if (markers) {
    const kept = markers.filter(id => !ids.has(id))

    if (kept.length !== markers.length) {
      setMarkerBucket(key, kept)
    }
  }

  const current = $unreadFinishedSessionIds.get()
  const nextIds = current.filter(id => !ids.has(id))

  if (nextIds.length !== current.length) {
    $unreadFinishedSessionIds.set(nextIds)
  }
}

/** The backend read last taken into account per chat. A row that repeats it says nothing about a turn
 *  that has finished since, whose own page is still on its way. */
const knownReads = new Map<string, number>()

/** The backend reports a NEW read (`last_read_at`, written by any surface) with nothing unread after it.
 *  NULL means never tracked and 0 means marked unread: neither is a read. */
function readOnBackendSinceActivity(row: SessionInfo): boolean {
  const readAt = row.last_read_at

  if (!readAt || row.unread !== false) {
    return false
  }

  const key = JSON.stringify([row.connection_id ?? '', profileKeyForRow(row), sessionPinId(row)])
  const isNew = knownReads.get(key) !== readAt
  knownReads.set(key, readAt)

  return isNew
}

// A list refresh can seed a whole page at once. Copy each changed profile only
// on its first write. Later rows must see earlier writes to the same lineage,
// while subscribers holding the old snapshot must never see it mutate.
function seenCountBatch() {
  const seen = $sessionSeenCounts.get()
  const changed = new Map<string, Record<string, number>>()

  const bucketFor = (profile: string) => changed.get(profile) ?? seen[profile]

  function write(profile: string, durableId: string, count: number) {
    let bucket = changed.get(profile)

    if (!bucket) {
      bucket = { ...seen[profile] }
      changed.set(profile, bucket)
    }

    // Caller-supplied ids, including "__proto__", are own data properties.
    Object.defineProperty(bucket, durableId, { configurable: true, enumerable: true, value: count, writable: true })
  }

  const snapshot = (): null | SeenCounts => (changed.size ? { ...seen, ...Object.fromEntries(changed) } : null)

  return { bucketFor, snapshot, write }
}

/** Seed/refresh watermarks from freshly loaded lists: the SELECTED session
 *  tracks its live count (it's on screen — nothing there is unread), and a
 *  session never seen before seeds at its current count instead of lighting
 *  up green on first sight. A row read on another surface since its last
 *  activity (backend `last_read_at`) tracks its live count too. Other known
 *  rows are left alone — the gap between their watermark and live count IS
 *  the unread signal. */
function ingestRows(rows: readonly SessionInfo[]): void {
  // Only the OWNING profile's row counts as on-screen: a same-id row in
  // another profile is a different session and keeps its unread gap.
  const onScreen = onScreenIds().map(id => ({ id, profile: focusedTileOwner(id) ?? resolveSelectedOwnerProfile(id) }))
  const batch = seenCountBatch()

  for (const row of rows) {
    if (!Number.isFinite(row.message_count)) {
      continue
    }

    const profile = profileKeyForRow(row)
    const durableId = sessionPinId(row)
    const bucket = batch.bucketFor(profile)

    // On screen, or read on another surface (Mobile, another window) since its last activity: the
    // backend owns read state and this record is its cache, so any lingering marker is stale.
    if (onScreen.some(s => s.profile === profile && isSelected(row, s.id)) || readOnBackendSinceActivity(row)) {
      if (bucket?.[durableId] !== row.message_count) {
        batch.write(profile, durableId, row.message_count)
      }

      const markers = $unreadFinishedMarkers.get()[profile]

      if (markers) {
        const kept = markers.filter(id => id !== durableId && !sessionMatchesStoredId(row, id))

        if (kept.length !== markers.length) {
          setMarkerBucket(profile, kept)
        }
      }
    } else if (!bucket || !(durableId in bucket)) {
      batch.write(profile, durableId, row.message_count)
    }
  }

  const next = batch.snapshot()

  if (next) {
    $sessionSeenCounts.set(pruneSeenCounts(next, rows))
  }
}

function pruneSeenCounts(seen: SeenCounts, rows: readonly SessionInfo[]): SeenCounts {
  const total = Object.values(seen).reduce((sum, bucket) => sum + Object.keys(bucket).length, 0)

  if (total <= SEEN_COUNTS_CAP) {
    return seen
  }

  const markers = $unreadFinishedMarkers.get()
  const keep = new Map<string, Set<string>>()

  const keepFor = (profile: string): Set<string> => {
    let ids = keep.get(profile)

    if (!ids) {
      ids = new Set(markers[profile] ?? [])
      keep.set(profile, ids)
    }

    return ids
  }

  for (const row of rows) {
    keepFor(profileKeyForRow(row)).add(sessionPinId(row))
  }

  const next: SeenCounts = {}

  for (const [profile, bucket] of Object.entries(seen)) {
    const allowed = keepFor(profile)
    const kept = Object.fromEntries(Object.entries(bucket).filter(([id]) => allowed.has(id)))

    if (Object.keys(kept).length) {
      next[profile] = kept
    }
  }

  return next
}

/** Recompute the transient unread atom from persisted state + loaded rows.
 *  Runs after every list refresh — including the first one after a cold
 *  start, which is what brings green dots back from a restart. Stored ids
 *  already flagged by the live edge but not (yet) present in any list — a
 *  brand-new session's first turn isn't flushed to the list until persisted —
 *  are preserved, not dropped. */
function recomputeUnread(): void {
  const onScreen = onScreenIds()
  const markers = $unreadFinishedMarkers.get()
  const seen = $sessionSeenCounts.get()
  // Unlisted owner markers don't need a session row. Restore their count
  // too: otherwise a switch preserves the dot but disables Mark all as read.
  const unread = Object.values(markers).flatMap(ids => ids.filter(id => id.startsWith(OWNER_MARKER)))

  const isMarked = (row: SessionInfo, durableId: string): boolean => {
    const bucket = markers[profileKeyForRow(row)]

    return Boolean(bucket?.includes(durableId) || bucket?.includes(row.id))
  }

  // A live completion can arrive before its row. Remove every loaded alias
  // from the pending set as we go, instead of rescanning all lists per dot.
  const current = $unreadFinishedSessionIds.get()
  const pending = new Set(current)

  function loaded(row: SessionInfo) {
    if (!pending.size) {
      return
    }

    pending.delete(row.id)
    if (row._lineage_root_id != null) {
      pending.delete(row._lineage_root_id)
    }
    for (const id of row._lineage_ids ?? []) {
      pending.delete(id)
    }
  }

  // Watermark + marker unread for chat and cron rows. The selected skip stays
  // profile-blind here (unlike the persisted writes): the paint layer is keyed
  // by row id, so dotting a same-id row from another profile would just put a
  // dot on the session you have open.
  for (const row of rowsFor([$sessions.get(), $cronSessions.get()])) {
    loaded(row)
    if (isOnScreen(row, onScreen)) {
      continue
    }

    const durableId = sessionPinId(row)
    const watermark = seen[profileKeyForRow(row)]?.[durableId]

    const exceedsWatermark =
      typeof watermark === 'number' && Number.isFinite(row.message_count) && row.message_count > watermark

    if (exceedsWatermark || isMarked(row, durableId)) {
      unread.push(row.id)
    }
  }

  // Messaging rows: explicit (live-edge) markers only — see header comment.
  for (const row of $messagingSessions.get()) {
    loaded(row)
    if (!isOnScreen(row, onScreen) && isMarked(row, sessionPinId(row))) {
      unread.push(row.id)
    }
  }

  // Owner markers were restored above.
  for (const id of pending) {
    if (!id.startsWith(OWNER_MARKER) && !onScreen.includes(id)) {
      unread.push(id)
    }
  }

  const next = stableArray(current, unread)

  if (next !== current) {
    $unreadFinishedSessionIds.set([...next])
  }
}

// COLD-BOOT REHYDRATE — module evaluation can race Chromium's storage-area
// load: an early read comes back empty, the atoms seed their fallbacks, and
// the first ingest would then re-seed every row and write that emptiness
// back over the real record. By the time the first session list arrives
// (seconds later, over IPC) storage is reliably readable, so re-read both
// keys once right before the first ingest and adopt the disk state, keeping
// any entry this window already wrote in the meantime (a live edge or an
// ack beats the stale disk copy for its own key).
let rehydratedFromDisk = false

function rehydrateFromDiskOnce(): void {
  if (rehydratedFromDisk) {
    return
  }

  rehydratedFromDisk = true

  try {
    const rawSeen = readKey('hermes.desktop.sessionSeenCounts')
    const diskSeen = rawSeen ? sanitizeSeenCounts(JSON.parse(rawSeen) as unknown) : {}
    const memorySeen = $sessionSeenCounts.get()
    const mergedSeen: SeenCounts = { ...diskSeen }

    for (const [profile, bucket] of Object.entries(memorySeen)) {
      mergedSeen[profile] = { ...mergedSeen[profile], ...bucket }
    }

    $sessionSeenCounts.set(mergedSeen)

    const rawMarkers = readKey('hermes.desktop.unreadFinishedSessions')
    const diskMarkers = rawMarkers ? sanitizeMarkers(JSON.parse(rawMarkers) as unknown) : {}
    const memoryMarkers = $unreadFinishedMarkers.get()
    const merged = markerRecord(diskMarkers)

    for (const [profile, ids] of Object.entries(memoryMarkers)) {
      merged[profile] = [...new Set([...(merged[profile] ?? []), ...ids])]
    }

    $unreadFinishedMarkers.set(merged)
  } catch {
    // Unreadable storage: keep the in-memory state — same fallback the
    // atoms started from.
  }
}

/** False only when the chat opened as *id* belongs to someone else: a same-id chat of theirs. The focused
 *  tab names its own owner. Main's is *route*, else its recorded routes: when those disagree, nothing says
 *  whose chat it is and none is read. With no route at all, any row of that id may be the opened one. */
export function isOwnedByOpenedChat(row: SessionInfo, id: string, route?: null | SessionOwnerRoute): boolean {
  const tile = focusedTileOwner(id)
  const routes = route ? [route] : getSessionOwnerHints(id)
  const owners = tile ? [tile] : routes.map(owner => normalizeProfileKey(owner.targetProfile || owner.profile))

  return owners.every(owner => owner === profileKeyForRow(row))
}

/** Whether *row* is the chat in front: the focused tab, else the primary selection, of its own profile. */
export function isFocusedChat(row: SessionInfo): boolean {
  const id = $focusedStoredSessionId.get()

  return (
    Boolean(id) &&
    isSelected(row, id) &&
    profileKeyForRow(row) === (focusedTileOwner(id!) ?? resolveSelectedOwnerProfile(id!))
  )
}

function onListChange(): void {
  rehydrateFromDiskOnce()
  ingestRows(rowsFor([$sessions.get(), $cronSessions.get(), $messagingSessions.get()]))
  recomputeUnread()
}

// Wiring: module-scope listeners, same pattern as session-states.ts's
// $selectedStoredSessionId listener. Loaded via session-states.ts (the live
// edge imports markSessionUnreadFinished), so it's active wherever unread is.
// ONLY the primary window maintains the persisted records: a secondary window
// (single-chat pop-out, watch window) sees a sliver of the session lists, and
// letting it seed/ack against that partial view would clobber the primary's
// whole-record writes — same isolation rule as the persisted session tiles.
if (!isSecondaryWindow() && !isBrowserWindow()) {
  $markAllReadVersion.listen(ackOwnerMarkers)
  $sessions.listen(onListChange)
  $cronSessions.listen(onListChange)
  $messagingSessions.listen(onListChange)

  // Opening a session acks it durably (the transient atom is already cleared
  // synchronously by setSelectedStoredSessionId — this is the persisted half).
  // Unary on purpose: nanostores hands a listener (value, oldValue), and the
  // old selection would otherwise arrive as the profile hint.
  $selectedStoredSessionId.listen(id => ackSessionWithOwnerHints(id))
}
