/**
 * The group-chat room store: the room atoms, the durable record in plugin
 * storage, the bounded cross-client projection that rides the default
 * profile's ui_meta, and the small pure helpers every room surface shares
 * (identity, thread ids, entry append, the #93127 decision predicates).
 *
 * The sync projection lives here rather than in its own module because
 * updateGroupChat schedules it and the scheduler reads the same atom — one
 * store, one writer.
 */

import { atom, host, randomUuid } from '@hermes/plugin-sdk'

import { $botMeta, $lastRoster, botRosterKey } from './data'
import {
  groupWithoutId,
  localGroupName,
  namedInJob,
  type OldCopy,
  placeGroupChat,
  retiredGroupKeys,
  sharedGroupName
} from './group-chat-identity'
import { durableGroupChatRoom } from './group-chat-record'
import type { GatewayHosting } from './group-chat-scope'
import {
  gatewayHosting,
  isForeignMirroredRoom,
  memberProvenAt,
  ownProof,
  ownsMembership,
  roomHostedOn,
  servedAgents,
  stampMemberHosts
} from './group-chat-scope'
import type { GroupEngine } from './group-engine'
import { gatewayGroupEngine, gatewayGroupIdentityConflicts, stickyGroupEngine } from './group-engine'
import { groupMemberReferencesConnection, markOrphanedGroupMemberDescriptor } from './hygiene'
import { displayName } from './labels'
import { botRosterMeta } from './routing'
import { getPluginCtx, isRelayedBrowserSecondaryWindow } from './shared'
import type {
  Attachment,
  DurableGroupChat,
  GroupChat,
  GroupHold,
  GroupMember,
  GroupMessage,
  GroupMessageAuthor,
  GroupPrompt,
  RosterRow
} from './types'

/** Optional secondary navigation inside the Bots pane (group-chat rooms). */

/** Group-chat rooms: { [group]: { log: [{from:{kind,name},text,at}], watermarks:{[member]:idx}, epoch, running } }.
 *  Log + watermarks persist via plugin storage; epoch/running are runtime-only. */
export const $groupChats = atom<Record<string, GroupChatRoom>>({})
/** Group whose room view is open in the Bots pane (secondary navigation
 *  inside the pane; a normal row click returns to the roster). */
export const $groupChatWorkspace = atom<null | string>(null)
/** Groups whose latest room activity mentions @user — the needs-you badge. */
export const $groupNeedsYou = atom<Record<string, boolean>>({})
// Pending prompts (clarify questions AND command approvals) raised inside
// hidden group-member sessions, keyed `${group}::${memberKey}` (#90694).
// Members run in invisible plumbing sessions, so a member's blocking prompt
// used to park server-side with no surface to answer it — the user saw
// "is thinking…" until the prompt timeout. The turn poll mirrors each
// member's `open_requests` / `pending_approval` resume fields in here;
// the room renders answer cards from it.
export const $groupClarify = atom<Record<string, GroupPrompt>>({})

const GROUP_CHAT_SYNC_META_KEY = 'hermes-bots-groups'
// Gateway ui_meta is capped after Python JSON serialization. Keep a healthy
// margin below that limit because Python escapes Unicode while JS does not.
const GROUP_CHAT_SYNC_MAX_BYTES = 48000
const GROUP_CHAT_SYNC_MESSAGES = 16
const GROUP_CHAT_SYNC_TEXT_CHARS = 1200
const GROUP_CHAT_SYNC_TRUNCATION_MARK = '… [truncated]'
const GROUP_CHAT_SYNC_IMAGE_CHARS = 24000
let groupChatSyncTimer: ReturnType<typeof setTimeout> | null = null

/** One room inside the bounded ui_meta projection: a compacted log plus the
 *  identity fields, without any of `GroupChat`'s runtime/orchestration state. */
interface GroupChatSyncRoom {
  engine?: GroupEngine
  holdDetection?: boolean
  image?: null | string
  log: GroupMessage[]
  members?: GroupMember[]
  name?: string
  /** At least this many earlier room entries exist that the projection does
   *  not carry (head-trimmed to the message/byte budget). */
  omitted?: number
  revision?: number
  roomId?: string
}

/** The v3 envelope stored under the default profile's `hermes-bots-groups`
 *  ui_meta key. `deleted` maps a room key to its tombstone revision. */
interface GroupChatSyncSnapshot {
  deleted?: Record<string, number>
  rooms: Record<string, GroupChatSyncRoom>
  updatedAt?: number
  version: number
}

/** A queued publish for one gateway, coalesced while the debounce runs. */
interface GroupChatSyncJob {
  allowEmpty?: boolean
  changedRooms?: string[]
  connectionId: string
  deletedRooms?: (OldCopy | string)[]
}
// Fan-out scheduler state, keyed by gateway connectionId ('' = active/local).
// Every connected gateway is visited; each carries only the rooms with a
// member it hosts (group-chat-scope.ts), so a private room never lands on a
// shared gateway.
const groupChatSyncPendingByConnection = new Map<string, GroupChatSyncJob>()
const groupChatSyncInFlightConnections = new Set<string>()
const groupChatSyncRetryTimers = new Map<string, ReturnType<typeof setTimeout>>()
const groupChatSyncRetryCounts = new Map<string, number>()
export let groupChatSyncDisposed = false

// Durable disband memory in the mirror's own tombstone shape (room key ->
// tombstone revision). A pending sync job forgets its deletedRooms once the
// retry ladder gives up or the window closes, and "missing remote rooms are
// not deletions" — so a gateway mirror that missed the tombstone push would
// re-merge the room on every later pull. This map rides every publish and
// every pull merge until the room is gone from every mirror (#105275).
const groupChatTombstones: Record<string, number> = {}
const GROUP_CHAT_TOMBSTONES_KEY = 'group-chat-tombstones'
// Names fence only reads already in flight; they never become durable tombstones.
let disbandVersion = 0
const disbandedNames = new Map<string, number>()

export function groupChatTombstoneMemory(): Record<string, number> {
  return { ...groupChatTombstones }
}

/** Remember a disband durably — ONLY by roomId. A name key would outlive the
 *  room: a same-name recreate starts at syncRevision 0 and the memory is
 *  applied on every pull with `deletedRevision >= syncRevision`, so the
 *  fresh room would be deleted forever. Legacy name-only rooms keep the
 *  job-scoped tombstone of the pending sync (the pre-#105275 behaviour).
 *  Revision = the room's last known sync revision + 1, the ordering the
 *  live tombstone merge applies. */
export function rememberGroupChatTombstone(name: string, roomId?: null | string, syncRevision?: number) {
  if (typeof roomId !== 'string' || !roomId) {
    disbandedNames.set(name, ++disbandVersion)

    return Promise.resolve()
  }

  const key = `id:${roomId}`
  groupChatTombstones[key] = Math.max(Number(groupChatTombstones[key] || 0), Math.max(0, Number(syncRevision || 0)) + 1)

  for (const stale of Object.keys(groupChatTombstones)
    .sort((left, right) => groupChatTombstones[right] - groupChatTombstones[left])
    .slice(64)) {
    delete groupChatTombstones[stale]
  }

  try {
    return Promise.resolve(getPluginCtx()?.storage?.set?.(GROUP_CHAT_TOMBSTONES_KEY, { ...groupChatTombstones })).catch(
      () => undefined
    )
  } catch {
    return Promise.resolve()
  }
}

export function hydrateGroupChatTombstones(value: unknown) {
  for (const key of Object.keys(groupChatTombstones)) {
    delete groupChatTombstones[key]
  }

  if (!value || typeof value !== 'object' || Array.isArray(value)) {
    return
  }

  for (const [key, revision] of Object.entries(value as Record<string, unknown>)) {
    // Older builds persisted `name:` keys too; they are exactly the memory
    // that blocks a same-name recreate, so they are dropped on hydrate.
    if (key.startsWith('id:')) {
      groupChatTombstones[key] = Math.max(0, Number(revision || 0))
    }
  }
}

/** Cut one room body to a per-message budget and mark the cut (the sync
 *  projection and the per-turn delta window share the convention).
 *  Receivers used to see a silent mid-sentence slice with no signal that the
 *  body continued. Keep the mark inside the same char budget so CJK/envelope
 *  accounting does not grow. */
export function compactGroupChatSyncText(text: string, limit = GROUP_CHAT_SYNC_TEXT_CHARS) {
  const raw = String(text || '')

  if (raw.length <= limit) {
    return { text: raw }
  }

  const budget = Math.max(0, limit - GROUP_CHAT_SYNC_TRUNCATION_MARK.length)

  return {
    text: `${raw.slice(0, budget)}${GROUP_CHAT_SYNC_TRUNCATION_MARK}`,
    truncated: true as const
  }
}

/** #114341: the ui_meta mirror is the only on-disk copy of a room, so a
 *  head-trimmed log must say how many earlier entries it does not carry —
 *  a bare slice reads as "the user never said it". */
function noteGroupChatSyncOmitted(room: GroupChatSyncRoom, total: number) {
  const omitted = total - room.log.length

  if (omitted > 0) {
    room.omitted = omitted
  }
}

/** Conservative byte count for the gateway's ensure_ascii JSON encoding.
 *  Python also inserts separator spaces, so reserve one extra byte per JS
 *  structural separator on top of escaped Unicode code-point widths. */
export function groupChatGatewayJsonSize(value: unknown) {
  const json = JSON.stringify(value)
  let bytes = 0

  for (const character of json) {
    // Non-null: string iteration yields whole code points, never an empty string.
    const codePoint = character.codePointAt(0)!

    if (codePoint <= 0x7f) {
      bytes += 1

      if (character === ',' || character === ':') {
        bytes += 1
      }
    } else {
      bytes += codePoint <= 0xffff ? 6 : 12
    }
  }

  return bytes
}

/** Durable room identity for the sync projection. Rooms minted on current
 *  builds carry an immutable roomId; the projection keys rooms by
 *  `id:<roomId>` so rename is a display-name edit, not a distributed
 *  delete+create, and disband tombstones follow the room itself. Legacy
 *  rooms (no roomId) fall back to `name:<name>` keys with the older
 *  revision-gated tombstone semantics. */
export function groupChatRoomKey(name: string, room: GroupChat) {
  return typeof room?.roomId === 'string' && room.roomId
    ? `id:${room.roomId}`
    : `name:${sharedGroupName(String(name), room)}`
}

/** Lift any historical projection shape (v1 wall-clock, v2 name-keyed) to
 *  the v3 room-key shape so one merge path serves mixed-version fleets. */
function normalizeGroupChatSyncSnapshot(snapshot: GroupChatSyncSnapshot | null | undefined): GroupChatSyncSnapshot {
  if (!snapshot || typeof snapshot !== 'object') {
    return {
      version: 3,
      rooms: {},
      deleted: {}
    }
  }

  if (Number(snapshot.version || 0) >= 3) {
    return {
      version: 3,
      updatedAt: Number(snapshot.updatedAt || 0),
      rooms: snapshot.rooms && typeof snapshot.rooms === 'object' ? snapshot.rooms : {},
      deleted: snapshot.deleted && typeof snapshot.deleted === 'object' ? snapshot.deleted : {}
    }
  }

  const rooms: Record<string, GroupChatSyncRoom> = {}

  for (const [name, room] of Object.entries(snapshot.rooms || {})) {
    if (!room || !Array.isArray(room.log)) {
      continue
    }

    rooms[`name:${name}`] = {
      ...room,
      name
    }
  }

  const deleted: Record<string, number> = {}

  for (const [name, at] of Object.entries(snapshot.deleted || {})) {
    // v1 tombstones carried wall-clock ms, not gateway revisions — they must
    // not outrank real revisions.
    deleted[`name:${name}`] = Number(snapshot.version || 0) >= 2 ? Math.max(0, Number(at || 0)) : 0
  }

  return {
    version: 3,
    updatedAt: Number(snapshot.updatedAt || 0),
    rooms,
    deleted
  }
}

/** Compact, display-oriented copy of Desktop's room log for gateway clients.
 *  The live orchestration state stays in plugin storage; this bounded mirror
 *  rides the default profile's ui_meta so mobile can show the same messages.
 *  Newest rooms/messages win when the profile metadata size cap is reached. */
export function groupChatSyncSnapshot(
  // `revision` is the pre-`syncRevision` field name, still read below as a
  // fallback for rooms hydrated from an older plugin-storage record.
  all: Record<string, GroupChat & { revision?: number }> = $groupChats.get(),
  deleted: Record<string, number> = {}
): GroupChatSyncSnapshot {
  const ranked = Object.entries(all || {})
    // Empty runtime tombstones are used to stop an in-flight room after
    // disband. They are not real rooms and must never reappear on mobile.
    .filter(([, room]) => room && Array.isArray(room.log) && room.log.length > 0)
    .sort(([, left], [, right]) => {
      const leftAt = Number(left.log[left.log.length - 1]?.at || 0)
      const rightAt = Number(right.log[right.log.length - 1]?.at || 0)

      return rightAt - leftAt
    })

  const rooms: Record<string, GroupChatSyncRoom> = {}

  const boundedDeleted = Object.fromEntries(
    Object.entries(deleted)
      .sort(([, left], [, right]) => Number(right || 0) - Number(left || 0))
      .slice(0, 64)
  )

  const envelope: GroupChatSyncSnapshot = {
    version: 3,
    updatedAt: Date.now(),
    rooms,
    ...(Object.keys(boundedDeleted).length
      ? {
          deleted: boundedDeleted
        }
      : {})
  }

  for (const [name, room] of ranked) {
    const log: GroupMessage[] = room.log.slice(-GROUP_CHAT_SYNC_MESSAGES).map(entry => {
      const compacted = compactGroupChatSyncText(String(entry?.text || ''))

      return {
        ...(entry?.id
          ? {
              id: String(entry.id).slice(0, 160)
            }
          : {}),
        from: {
          kind: entry?.from?.kind === 'member' ? 'member' : 'user',
          name: String(entry?.from?.name || (entry?.from?.kind === 'member' ? 'Bot' : 'You')).slice(0, 128),
          ...(entry?.from?.source
            ? {
                source: String(entry.from.source).slice(0, 128)
              }
            : {}),
          // The speaker's install_id: the only author token other Desktops
          // can resolve (a bare `default` otherwise reads as their own).
          ...(entry?.from?.gateway
            ? {
                gateway: String(entry.from.gateway).slice(0, 128)
              }
            : {})
        },
        text: compacted.text,
        at: Number(entry?.at || 0),
        ...(entry?.thread
          ? {
              thread: String(entry.thread).slice(0, 128)
            }
          : {}),
        ...(compacted.truncated
          ? {
              truncated: true
            }
          : {})
      }
    })

    const compact: GroupChatSyncRoom = {
      name: sharedGroupName(String(name), room).slice(0, 64),
      ...(typeof room?.roomId === 'string' && room.roomId
        ? {
            roomId: String(room.roomId).slice(0, 128)
          }
        : {}),
      log,
      ...stickyGroupEngine(room),
      holdDetection: room.holdDetection !== false,
      revision: Math.max(0, Number(room?.syncRevision ?? room?.revision ?? 0)),
      members: (Array.isArray(room.members) ? room.members : []).slice(0, GROUP_CHAT_MAX_MEMBERS).map(member => ({
        name: String(member?.name || '').slice(0, 128),
        ...(member?.handle
          ? {
              handle: String(member.handle).slice(0, 128)
            }
          : {}),
        ...(member?.connectionId
          ? {
              connectionId: String(member.connectionId).slice(0, 128)
            }
          : {}),
        ...(member?.connectionKind
          ? {
              connectionKind: String(member.connectionKind).slice(0, 64)
            }
          : {}),
        // Hosting identity every Desktop agrees on: scopes the mirror to the
        // gateways that host a member (group-chat-scope.ts).
        ...(member?.installId
          ? {
              installId: String(member.installId).slice(0, 128)
            }
          : {}),
        // Also when it equals the name: a copy without it is an older one (`ownProof`).
        ...(member?.targetProfile ? { targetProfile: String(member.targetProfile).slice(0, 128) } : {}),
        ...(member?.connectionLabel
          ? {
              connectionLabel: String(member.connectionLabel).slice(0, 128)
            }
          : {}),
        ...(member?.sourceScoped
          ? {
              sourceScoped: true
            }
          : {}),
        ...(member?.hermesHandleTaken
          ? {
              hermesHandleTaken: true
            }
          : {})
      })),
      ...(typeof room?.image === 'string' && room.image.length <= GROUP_CHAT_SYNC_IMAGE_CHARS
        ? {
            image: room.image
          }
        : {})
    }

    const key = groupChatRoomKey(name, room)
    rooms[key] = compact
    noteGroupChatSyncOmitted(compact, room.log.length)

    while (compact.log.length > 1 && groupChatGatewayJsonSize(envelope) > GROUP_CHAT_SYNC_MAX_BYTES) {
      compact.log.shift()
      noteGroupChatSyncOmitted(compact, room.log.length)
    }

    if (compact.image && groupChatGatewayJsonSize(envelope) > GROUP_CHAT_SYNC_MAX_BYTES) {
      delete compact.image
    }

    if (groupChatGatewayJsonSize(envelope) > GROUP_CHAT_SYNC_MAX_BYTES) {
      delete rooms[key]
    }
  }

  return envelope
}

export function groupChatSyncEntryKey(entry: GroupMessage) {
  if (entry?.id) {
    return `id:${String(entry.id)}`
  }

  return JSON.stringify([
    Number(entry?.at || 0),
    String(entry?.from?.kind || ''),
    String(entry?.from?.name || ''),
    String(entry?.from?.source || ''),
    // Threadless entries (pre-thread rooms, older Desktop builds) get
    // SYNTHETIC `legacy-N` ids from assignLegacyThreads. Those ids are
    // position-derived — not stable across a gateway round-trip (the
    // projection copy may be threadless or numbered differently). Collapse
    // the whole synthetic family to one bucket, or the merge duplicates
    // every id-less entry — shifting watermarks and manufacturing phantom
    // member turns that re-submit into busy sessions.
    String(entry?.thread || 'legacy').replace(/^legacy-\d+$/, 'legacy'),
    String(entry?.text || '')
  ])
}

/** Members dedupe on durable identity — the same (connectionId, name) pair
 *  botRosterKey seats them by everywhere else. `connectionLabel` and `handle`
 *  are display strings each machine re-derives (a connection rename, an older
 *  build with no handle), so keying on them seats one bot twice; both copies
 *  then answer to a single groupMemberKey in watermarks/sessions/stranded and
 *  the round engine gives that bot two turns. Deliberately unconditional,
 *  unlike groupMemberKey: the projection stamps `remoteSource` onto members it
 *  merges in, so a scoped/unscoped branch would fork a member from its own
 *  previously-merged copy. */
function groupChatSyncMemberKey(member: GroupMember) {
  return botRosterKey(member)
}

/** Keys of the members this Desktop seated itself (never copied in). */
function groupChatSeatedHere(members: GroupMember[] | undefined) {
  return new Set(
    (Array.isArray(members) ? members : []).filter(member => !member?.mirrored).map(groupChatSyncMemberKey)
  )
}

function mirroredMark(seatedHere: Set<string>, member: GroupMember) {
  return seatedHere.has(groupChatSyncMemberKey(member)) ? {} : { mirrored: true as const }
}

/** Merge two bounded projections without treating an absent room/message as
 *  deletion. Rooms are identified by durable room keys (id:<roomId> when the
 *  room carries one), so a rename is a same-key field update — never a
 *  distributed delete+create — and a disband tombstone follows the room
 *  itself. Gateway revisions order identity/membership/picture and
 *  tombstones; stable message ids make concurrent log union idempotent.
 *  `changedRooms`/`deletedRooms` accept display names or room keys. */
export function mergeGroupChatSyncSnapshots(
  remote: GroupChatSyncSnapshot | null | undefined,
  local: GroupChatSyncSnapshot | null | undefined,
  {
    changedRooms = [],
    deletedRooms = [],
    writeRevision = 0
  }: { changedRooms?: string[]; deletedRooms?: string[]; writeRevision?: number } = {}
) {
  const remoteNorm = normalizeGroupChatSyncSnapshot(remote)
  const localNorm = normalizeGroupChatSyncSnapshot(local)

  const keysFor = (label: string, norm: GroupChatSyncSnapshot) => {
    const keys = new Set<string>()

    for (const [key, room] of Object.entries(norm.rooms || {})) {
      if (key === label || String(room?.name || '') === label || key === `name:${label}`) {
        keys.add(key)
      }
    }

    if (String(label).startsWith('id:') || String(label).startsWith('name:')) {
      keys.add(label)
    } else if (!keys.size) {
      keys.add(`name:${label}`)
    }

    return keys
  }

  const changed = new Set<string>()

  for (const label of changedRooms) {
    for (const key of keysFor(label, localNorm)) {
      changed.add(key)
    }
  }

  const deleted: Record<string, number> = {}

  for (const source of [remoteNorm, localNorm]) {
    for (const [key, at] of Object.entries(source.deleted || {})) {
      deleted[key] = Math.max(Number(deleted[key] || 0), Math.max(0, Number(at || 0)))
    }
  }

  for (const label of deletedRooms) {
    for (const key of new Set([...keysFor(label, remoteNorm), ...keysFor(label, localNorm)])) {
      // Rename passes changedRooms:[newName] + deletedRooms:[oldName]. For an
      // id-keyed room both labels resolve to the SAME durable key (the remote
      // copy still carries the old display name), and id tombstones are
      // final — so tombstoning here would kill the room being renamed. A key
      // that is being written this cycle is a rename target, not a disband.
      if (changed.has(key)) {
        continue
      }

      deleted[key] = Math.max(Number(deleted[key] || 0), Number(writeRevision || 0))
    }
  }

  const rooms: Record<string, GroupChatSyncRoom> = {}
  const roomKeys = new Set([...Object.keys(remoteNorm.rooms || {}), ...Object.keys(localNorm.rooms || {})])

  for (const key of roomKeys) {
    const remoteRoom = remoteNorm.rooms?.[key]
    const localRoom = localNorm.rooms?.[key]

    if ((!remoteRoom || !Array.isArray(remoteRoom.log)) && (!localRoom || !Array.isArray(localRoom.log))) {
      continue
    }

    const remoteRevision = Math.max(0, Number(remoteRoom?.revision || 0))
    // Either writer's head trim is a lower bound on what the union still lacks.
    const omitted = Math.max(Number(remoteRoom?.omitted || 0), Number(localRoom?.omitted || 0))

    // A changed room withheld from this gateway leaves its copy there as it is. Each gateway counts its own
    // writes, so one that is behind must not give an edit a lower number than it has here (`groupChatEdited`).
    const localRevision = Math.max(
      0,
      Number(localRoom?.revision || 0),
      localRoom && changed.has(key) ? writeRevision : 0
    )

    const entries = new Map<string, GroupMessage>()

    for (const entry of [...(remoteRoom?.log || []), ...(localRoom?.log || [])]) {
      entries.set(groupChatSyncEntryKey(entry), entry)
    }

    // Identity fields (display name, membership, picture) follow the higher
    // revision; a tie unions members and prefers the local writer's fields.
    let identity: GroupChatSyncRoom | undefined
    let members: GroupMember[]
    let image: null | string | undefined
    let holdDetection = true

    if (localRevision > remoteRevision) {
      identity = localRoom
      members = [...(localRoom?.members || [])]
      image = localRoom?.image
      holdDetection = localRoom?.holdDetection !== false
    } else if (remoteRevision > localRevision) {
      identity = remoteRoom
      members = [...(remoteRoom?.members || [])]
      image = remoteRoom?.image
      holdDetection = remoteRoom?.holdDetection !== false
    } else {
      identity = localRoom || remoteRoom
      const byId = new Map<string, GroupMember>()

      for (const member of [...(remoteRoom?.members || []), ...(localRoom?.members || [])]) {
        byId.set(groupChatSyncMemberKey(member), member)
      }

      members = [...byId.values()]
      image = Object.prototype.hasOwnProperty.call(localRoom || {}, 'image') ? localRoom.image : remoteRoom?.image
      holdDetection = Object.prototype.hasOwnProperty.call(localRoom || {}, 'holdDetection')
        ? localRoom?.holdDetection !== false
        : remoteRoom?.holdDetection !== false
    }

    rooms[key] = {
      ...(identity?.name
        ? {
            name: identity.name
          }
        : {}),
      ...(identity?.roomId || (key.startsWith('id:') ? key.slice(3) : '')
        ? {
            roomId: identity?.roomId || key.slice(3)
          }
        : {}),
      log: [...entries.values()].sort((left, right) => {
        const byTime = Number(left?.at || 0) - Number(right?.at || 0)

        return byTime || groupChatSyncEntryKey(left).localeCompare(groupChatSyncEntryKey(right))
      }),
      holdDetection,
      // Set once at creation and never cleared, so either side's mark holds.
      ...stickyGroupEngine(localRoom, remoteRoom),
      members,
      revision: Math.max(remoteRevision, localRevision),
      ...(omitted > 0
        ? {
            omitted
          }
        : {}),
      ...(typeof image === 'string' && image
        ? {
            image
          }
        : {})
    }
  }

  for (const [key, deletedRevision] of Object.entries(deleted)) {
    if (key.startsWith('id:')) {
      // Tombstones for id-keyed rooms are FINAL: the roomId is minted once
      // and never reused (same-name recreation mints a fresh id), so a
      // resurrect-by-revision race is structurally impossible. Keep the
      // tombstone even when a lagging gateway's copy carries a higher
      // revision — that copy is the resurrection this exists to prevent.
      delete rooms[key]
    } else if (Number(deletedRevision || 0) >= Number(rooms[key]?.revision || 0)) {
      delete rooms[key]
    } else {
      delete deleted[key]
    }
  }

  return groupChatSyncEnvelope(rooms, deleted)
}

/** Assemble + size-bound a v3 envelope from already-compacted rooms. */
function groupChatSyncEnvelope(
  rooms: Record<string, GroupChatSyncRoom>,
  deleted: Record<string, number> = {}
): GroupChatSyncSnapshot {
  const boundedDeleted = Object.fromEntries(
    Object.entries(deleted)
      .sort(([, left], [, right]) => Number(right || 0) - Number(left || 0))
      .slice(0, 64)
  )

  const envelope: GroupChatSyncSnapshot = {
    version: 3,
    updatedAt: Date.now(),
    rooms,
    ...(Object.keys(boundedDeleted).length
      ? {
          deleted: boundedDeleted
        }
      : {})
  }

  const ranked = Object.entries(rooms).sort(([, left], [, right]) => {
    const leftAt = Number(left?.log?.[left.log.length - 1]?.at || 0)
    const rightAt = Number(right?.log?.[right.log.length - 1]?.at || 0)

    return leftAt - rightAt
  })

  for (const [key, room] of ranked) {
    while ((room.log?.length || 0) > 1 && groupChatGatewayJsonSize(envelope) > GROUP_CHAT_SYNC_MAX_BYTES) {
      room.log.shift()
      room.omitted = (room.omitted || 0) + 1
    }

    if (room.image && groupChatGatewayJsonSize(envelope) > GROUP_CHAT_SYNC_MAX_BYTES) {
      delete room.image
    }

    if (groupChatGatewayJsonSize(envelope) > GROUP_CHAT_SYNC_MAX_BYTES) {
      delete rooms[key]
    }
  }

  return envelope
}

const disbandedDuringRead = (roomId: string | null, name: string, started: number) =>
  !roomId && (disbandedNames.get(name) ?? 0) > started

function fenceGroupChatRead(snapshot: GroupChatSyncSnapshot | null, started: number): GroupChatSyncSnapshot {
  const remote = normalizeGroupChatSyncSnapshot(snapshot)

  return {
    ...remote,
    rooms: Object.fromEntries(
      Object.entries(remote.rooms).filter(
        ([key, room]) =>
          !disbandedDuringRead(
            room.roomId || (key.startsWith('id:') ? key.slice(3) : null),
            room.name || key.slice(5),
            started
          )
      )
    )
  }
}

/** Merge the gateway's bounded display projection into Desktop's richer room
 *  state without discarding local session/watermark/runtime fields. Missing
 *  remote rooms/messages are not deletions; only explicit tombstones remove a
 *  room, and a genuinely newer local message wins over a stale tombstone. */
export function mergeRemoteGroupChatSnapshotIntoRooms(
  remote: GroupChatSyncSnapshot | null | undefined,
  current: Record<string, GroupChat> = $groupChats.get(),
  {
    preserveRooms = [],
    deletedRooms = [],
    tombstones = {},
    readStarted = disbandVersion
  }: {
    deletedRooms?: (OldCopy | string)[]
    preserveRooms?: string[]
    tombstones?: Record<string, number>
    readStarted?: number
  } = {}
) {
  const remoteNorm = normalizeGroupChatSyncSnapshot(remote)

  // Remote tombstones plus this Desktop's durable disband memory: a mirror
  // that missed the tombstone push still projects the room, and without the
  // local memory it would resurrect here on every pull (#105275).
  const deleted: Record<string, number> = { ...tombstones }

  for (const [key, at] of Object.entries(remoteNorm.deleted || {})) {
    deleted[key] = Math.max(Number(deleted[key] || 0), Math.max(0, Number(at || 0)))
  }

  const rooms: Record<string, GroupChat> = {
    ...(current || {})
  }

  const preserved = namedInJob(preserveRooms)
  // A delayed sync read can predate the pending delete job. Runtime tombstones
  // still prove this exact local room was disbanded; never refill them from that read.
  const disbanding = Object.keys(rooms).filter(name => rooms[name]?.tombstone)
  const locallyDeleted = namedInJob([...deletedRooms, ...disbanding.map(name => groupChatRoomKey(name, rooms[name]))])

  // deletedRooms names a pending local disband. It must hide the REMOTE copy
  // of that room, but a live local record under the same name is newer than
  // the disband (the disband itself leaves nothing, or only the flagged
  // runtime tombstone, under that name): a same-name recreate that landed
  // inside the sync window. Only the disbanded record itself may be dropped.
  const dropLocallyDeleted = (name: null | string | undefined) => {
    if (!name || (rooms[name] && !rooms[name].tombstone)) {
      return
    }

    delete rooms[name]
  }

  // Local rooms indexed by durable identity so an id-keyed projection room
  // finds its local twin even when the display name changed remotely.
  const localByRoomId = new Map<string, string>()

  for (const [name, room] of Object.entries(rooms)) {
    if (typeof room?.roomId === 'string' && room.roomId) {
      localByRoomId.set(room.roomId, name)
    }
  }

  for (const [key, projected] of Object.entries(remoteNorm.rooms || {})) {
    if (!projected || !Array.isArray(projected.log)) {
      continue
    }

    const projectedRoomId = projected.roomId || (key.startsWith('id:') ? key.slice(3) : null)

    const displayName = String(
      projected.name ||
        (projectedRoomId && localByRoomId.get(projectedRoomId)) ||
        (key.startsWith('name:') ? key.slice(5) : key)
    )
    const localName = localGroupName(projectedRoomId, displayName, projected.log, localByRoomId, rooms)

    if (
      disbandedDuringRead(projectedRoomId, displayName, readStarted) ||
      locallyDeleted(displayName, projectedRoomId, projected.log)
    ) {
      dropLocallyDeleted(projectedRoomId ? localName : displayName)

      continue
    }

    const existing: Partial<GroupChat> = localName ? rooms[localName] : {}

    const identity = { ...projected, roomId: projectedRoomId }

    if (
      gatewayGroupIdentityConflicts(existing, identity) ||
      gatewayGroupIdentityConflicts(rooms[displayName] || {}, identity)
    ) {
      continue
    }
    const remoteRevision = Math.max(0, Number(projected.revision || 0))
    const localRevision = Math.max(0, Number(existing.syncRevision || 0))

    const entries = new Map<string, GroupMessage>(
      (Array.isArray(existing.log) ? existing.log : []).map(entry => [groupChatSyncEntryKey(entry), entry])
    )

    const members = new Map<string, GroupMember>(
      (Array.isArray(existing.members) ? existing.members : []).map(member => [groupChatSyncMemberKey(member), member])
    )

    const seatedHere = groupChatSeatedHere(existing.members)
    const before = new Map(members)

    for (const entry of projected.log) {
      const entryKey = groupChatSyncEntryKey(entry)

      // The projection is COMPACT (truncated text, no images). When the same
      // entry exists locally, the local rich copy is authoritative — merging
      // the compact twin over it would strip attachments and retrigger
      // watermark deltas for members that already saw it (phantom rounds).
      if (!entries.has(entryKey)) {
        entries.set(entryKey, entry)
      }
    }

    const isPreserved = preserved(
      localName ? sharedGroupName(localName, rooms[localName]) : displayName,
      existing.roomId
    )

    // Membership follows the higher revision (a tie unions, as the publish
    // merge does). An OLDER projection never unions: a room-side roster edit
    // bumps the local revision precisely so a lagging mirror cannot re-seat
    // the member it just removed.
    if (!isPreserved && remoteRevision >= localRevision) {
      if (remoteRevision > localRevision) {
        members.clear()
      }

      for (const member of Array.isArray(projected.members) ? projected.members : []) {
        // This Desktop's own seat read back from a mirror (its own publish
        // included) keeps its trust; any other descriptor is another
        // Desktop's and is marked so (group-chat-scope.ts).
        members.set(groupChatSyncMemberKey(member), {
          ...ownProof(before.get(groupChatSyncMemberKey(member)), member),
          ...member,
          remoteSource: true,
          ...mirroredMark(seatedHere, member)
        })
      }
    }

    const log = assignLegacyThreads(
      [...entries.values()].sort((left, right) => {
        const byTime = Number(left?.at || 0) - Number(right?.at || 0)

        return byTime || groupChatSyncEntryKey(left).localeCompare(groupChatSyncEntryKey(right))
      })
    )

    const bounded = trimGroupChatLog(log, existing.watermarks || {})

    // A remote rename with a higher revision moves the local record to the
    // new display name; local views keyed by the old name follow on the
    // next repaint (roster derives from $groupChats keys).
    const { name: targetName, sharedName } = placeGroupChat(
      localName,
      displayName,
      !isPreserved && remoteRevision > localRevision,
      rooms
    )

    if (localName && targetName !== localName) {
      delete rooms[localName]
    }

    rooms[targetName] = {
      ...existing,
      log: bounded.log,
      holdDetection:
        !isPreserved && remoteRevision >= localRevision
          ? projected.holdDetection !== false
          : existing.holdDetection !== false,
      watermarks: bounded.watermarks,
      sessions: existing.sessions && typeof existing.sessions === 'object' ? existing.sessions : {},
      stranded: existing.stranded && typeof existing.stranded === 'object' ? existing.stranded : {},
      externalCursors:
        existing.externalCursors && typeof existing.externalCursors === 'object' ? existing.externalCursors : {},
      members: [...members.values()],
      sharedName,
      ...stickyGroupEngine(existing, projected),
      ...(projectedRoomId || existing.roomId
        ? {
            roomId: existing.roomId || projectedRoomId
          }
        : {}),
      image: isPreserved
        ? existing.image || null
        : remoteRevision >= localRevision && Object.prototype.hasOwnProperty.call(projected, 'image')
          ? projected.image || null
          : existing.image || null,
      syncRevision: isPreserved ? localRevision : Math.max(remoteRevision, localRevision),
      epoch: Number(existing.epoch || 0),
      running: Boolean(existing.running)
    }
  }

  // Re-index by roomId: a resurrected projection room may have just landed
  // under a roomId no local twin carried when the index was first built.
  localByRoomId.clear()

  for (const [name, room] of Object.entries(rooms)) {
    if (typeof room?.roomId === 'string' && room.roomId) {
      localByRoomId.set(room.roomId, name)
    }
  }

  for (const [key, deletedAt] of Object.entries(deleted)) {
    const deletedRoomId = key.startsWith('id:') ? key.slice(3) : null

    const targetName =
      deletedRoomId && localByRoomId.has(deletedRoomId)
        ? localByRoomId.get(deletedRoomId)
        : key.startsWith('name:')
          ? groupWithoutId(key.slice(5), rooms)
          : null

    if (!targetName || gatewayGroupEngine(rooms[targetName]).engine) {
      continue
    }

    if (deletedRoomId) {
      // Id tombstones are final — the id is never reused, so there is no
      // legitimate higher-revision recreation to protect.
      delete rooms[targetName]
    } else if (!preserved(key.slice(5))) {
      if (deletedAt >= Number(rooms[targetName]?.syncRevision || 0)) {
        delete rooms[targetName]
      }
    }
  }

  for (const name of disbanding) {
    dropLocallyDeleted(name)
  }

  return rooms
}

export function durableGroupChatRooms(all: Record<string, GroupChat> = $groupChats.get()) {
  const durable: Record<string, DurableGroupChat> = {}

  for (const [name, room] of Object.entries(all || {})) {
    // Disband tombstones are runtime-only coordination state (they hold the
    // epoch bump for an in-flight drive). Persisting one would resurrect the
    // room as an empty record on the next load AND keep its name "taken" for
    // same-name recreates.
    if (room && Array.isArray(room.log) && !room.tombstone) {
      durable[name] = durableGroupChatRoom(room)
    }
  }

  return durable
}

export function persistGroupChatRooms(all: Record<string, GroupChat> = $groupChats.get()) {
  try {
    return Promise.resolve(getPluginCtx()?.storage?.set?.('group-chats', durableGroupChatRooms(all))).catch(
      () => undefined
    )
  } catch {
    return Promise.resolve()
  }
}

/** Register-removed sweep: annotate (not delete) every persisted group-chat
 *  member owned by the deleted connection, in the atom AND plugin storage.
 *  Returns whether anything changed. */
export function sweepGroupChatMembersForRemovedConnection(connectionId: string) {
  const id = String(connectionId || '').trim()

  if (!id) {
    return false
  }

  let changed = false

  for (const [name, room] of Object.entries($groupChats.get())) {
    const members = Array.isArray(room?.members) ? room.members : []

    if (!members.some(member => groupMemberReferencesConnection(member, id) && !member?.sourceMissing)) {
      continue
    }

    changed = true
    updateGroupChat(name, (current: GroupChat) => ({
      ...current,
      members: (Array.isArray(current.members) ? current.members : []).map(member =>
        groupMemberReferencesConnection(member, id) ? markOrphanedGroupMemberDescriptor(member) : member
      )
    }))
  }

  return changed
}

function groupChatSyncConnectionId() {
  return String(host.state.connectionId?.get?.() || host.activeConnectionId?.() || '')
}

/** Route a sync job back to the gateway that was active when it was queued.
 *  A foreground switch during debounce must not write the old snapshot into
 *  the newly active gateway. */
async function groupChatSyncRequest<T>(
  job: GroupChatSyncJob,
  method: string,
  params: Record<string, unknown>
): Promise<T> {
  if (job.connectionId && typeof host.profileRoutes === 'function' && typeof host.requestProfile === 'function') {
    const routes = await host.profileRoutes()

    const route = (Array.isArray(routes) ? routes : []).find(candidate => {
      const profile = String(candidate?.targetProfile || candidate?.profile || '')

      return String(candidate?.connectionId || '') === job.connectionId && profile === 'default'
    })

    if (route) {
      return host.requestProfile(route, method, params)
    }
  }

  const currentConnectionId = groupChatSyncConnectionId()

  if (job.connectionId && currentConnectionId && job.connectionId !== currentConnectionId) {
    throw new Error('Group chat gateway changed before sync')
  }

  return host.request(method, params)
}

/** Keep only the rooms that belong on this gateway (one of their members
 *  lives there). The rest are copies an older Desktop spread to every
 *  gateway it reached: never adopted, and dropped by the next publish. */
function scopeGroupChatSnapshot(snapshot: GroupChatSyncSnapshot | null, hosting: GatewayHosting) {
  if (!snapshot) {
    return snapshot
  }

  // A room whose membership this Desktop owns and that no longer has an
  // agent here: a copy no newer than that membership is stale (its last
  // agent here left), whatever members it still lists. A NEWER copy
  // carries a membership change made elsewhere and stays.
  const left = new Map(
    Object.entries($groupChats.get())
      .filter(([, room]) => ownsMembership(room) && !roomHostedOn(room, hosting))
      .map(([name, room]) => [groupChatRoomKey(name, room), Number(room.syncRevision || 0)])
  )

  const stale = (key: string, room: GroupChatSyncRoom) =>
    left.has(key) && Number(room.revision || 0) <= Number(left.get(key))
  const norm = normalizeGroupChatSyncSnapshot(snapshot)
  const rooms = Object.fromEntries(
    Object.entries(norm.rooms).filter(([key, room]) => !stale(key, room) && roomHostedOn(room, hosting))
  )

  return Object.keys(rooms).length < Object.keys(norm.rooms).length ? { ...norm, rooms } : snapshot
}

/** This Desktop's rooms with a member that is certain to be on `hosting`, as its mirror carries them. */
function groupChatRoomsFor(hosting: GatewayHosting) {
  return Object.fromEntries(
    Object.entries($groupChats.get())
      .filter(([, room]) =>
        (room.members || []).some(member =>
          memberProvenAt(
            member,
            {
              ...hosting,
              agents: servedAgents(
                $lastRoster.get().find(bot => !bot.ghost && botRosterKey(bot) === botRosterKey(member))
              )
            },
            room
          )
        )
      )
      .map(([name, room]) => [name, stampMemberHosts(room, hosting)])
  )
}

async function groupChatRemoteSnapshot(job: Pick<GroupChatSyncJob, 'connectionId'>) {
  const readStarted = disbandVersion

  const result = await groupChatSyncRequest<{ install_id?: string; profiles?: RosterRow[] }>(job, 'profiles.list', {
    include_sessions: false
  })

  const hosting = gatewayHosting(result, job.connectionId || groupChatSyncConnectionId())
  const profile = (Array.isArray(result?.profiles) ? result.profiles : []).find(row => row?.name === 'default')
  const stored = profile?.ui_meta?.[GROUP_CHAT_SYNC_META_KEY] as GroupChatSyncSnapshot | undefined
  const supportsCas = Boolean(profile && Object.prototype.hasOwnProperty.call(profile, 'ui_meta_revisions'))
  const raw = stored && typeof stored === 'object' && !Array.isArray(stored) ? stored : null

  return {
    // What this gateway's mirror may hold; `raw` is what it holds now, so a
    // publish rewrites a mirror still carrying leaked rooms.
    snapshot: scopeGroupChatSnapshot(raw, hosting),
    raw,
    hosting,
    revision: Math.max(0, Number(profile?.ui_meta_revisions?.[GROUP_CHAT_SYNC_META_KEY] || 0)),
    supportsCas,
    readStarted
  }
}

/** Take over what a gateway's mirror holds. */
async function readBackGroupChats(
  connectionId: string,
  { readStarted, snapshot }: Awaited<ReturnType<typeof groupChatRemoteSnapshot>>
) {
  if (!snapshot) {
    return false
  }

  const pending = groupChatSyncPendingByConnection.get(String(connectionId || ''))

  const merged = mergeRemoteGroupChatSnapshotIntoRooms(snapshot, $groupChats.get(), {
    preserveRooms: pending?.changedRooms || [],
    deletedRooms: pending?.deletedRooms || [],
    tombstones: groupChatTombstones,
    readStarted
  })

  $groupChats.set(merged)
  await persistGroupChatRooms(merged)

  return true
}

/** Pull the shared room projection into this Desktop before it publishes any
 *  local state. This is the receive half of the client-only sync contract. */
export async function pullGroupChatServerState(connectionId: string = groupChatSyncConnectionId()) {
  return readBackGroupChats(connectionId, await groupChatRemoteSnapshot({ connectionId }))
}

/** Drop rooms this Desktop only ever received from a gateway mirror and
 *  whose members live on none of the gateways it reaches: copies older
 *  builds spread to shared gateways. Needs a roster from EVERY gateway (an
 *  unanswered one might host a member), so partial evidence drops nothing.
 *  No tombstone: the room is not ours to delete, only to stop holding. */
export async function dropForeignGroupChats() {
  let gateways: GatewayHosting[]

  try {
    const targets = await groupChatSyncTargetConnections(true)
    gateways = await Promise.all(
      targets.map(async connectionId => (await groupChatRemoteSnapshot({ connectionId })).hosting)
    )
  } catch {
    return false
  }

  if (!gateways.length || gateways.some(gateway => !gateway.profiles.size)) {
    return false
  }

  const rooms = { ...$groupChats.get() }

  const foreign = Object.keys(rooms).filter(
    name =>
      !rooms[name]?.running && !gatewayGroupEngine(rooms[name]).engine && isForeignMirroredRoom(rooms[name], gateways)
  )

  if (!foreign.length) {
    return false
  }

  for (const name of foreign) {
    delete rooms[name]
  }

  if (foreign.includes(String($groupChatWorkspace.get()))) {
    $groupChatWorkspace.set(null)
  }

  $groupChats.set(rooms)
  await persistGroupChatRooms(rooms)
  // Rewrite every mirror now, even with no room left here: the publish
  // drops leaked rooms from each machine and keeps the ones it runs.
  scheduleGroupChatServerSync(rooms, { allowEmpty: true })

  return true
}

function groupChatSyncBackoff(connectionId: string) {
  const count = Number(groupChatSyncRetryCounts.get(connectionId) || 0)

  return Math.min(30000, 1000 * 2 ** Math.min(count, 5))
}

function mergeGroupChatSyncJobs(existing: GroupChatSyncJob | undefined, incoming: GroupChatSyncJob): GroupChatSyncJob {
  if (!existing || existing.connectionId !== incoming.connectionId) {
    return incoming
  }

  return {
    connectionId: incoming.connectionId,
    allowEmpty: Boolean(existing.allowEmpty || incoming.allowEmpty),
    changedRooms: [...new Set([...(existing.changedRooms || []), ...(incoming.changedRooms || [])])],
    deletedRooms: [...new Set([...(existing.deletedRooms || []), ...(incoming.deletedRooms || [])])]
  }
}

function groupChatSyncPayloadEqual(
  left: GroupChatSyncSnapshot | null | undefined,
  right: GroupChatSyncSnapshot | null | undefined
) {
  return (
    JSON.stringify(left?.rooms || {}) === JSON.stringify(right?.rooms || {}) &&
    JSON.stringify(left?.deleted || {}) === JSON.stringify(right?.deleted || {})
  )
}

/** Every default-profile gateway route this Desktop can currently reach.
 *  The publish visits ALL of them and writes each the rooms one of whose
 *  members it hosts, so gateway-only clients (Hermes Go, headless backends)
 *  see a room on every machine it runs on, whichever gateway a Desktop was
 *  foregrounding, and nowhere else. */
/** `complete`: throw unless the full route inventory was read (the leak
 *  cleanup must not judge from the active gateway alone). */
async function groupChatSyncTargetConnections(complete = false) {
  const targets = new Set<string>()
  const active = groupChatSyncConnectionId()
  targets.add(String(active || ''))

  // A relayed Webapp pop-out reaches only its pinned gateway: the opener tab syncs the others.
  const routed =
    !isRelayedBrowserSecondaryWindow() &&
    typeof host.profileRoutes === 'function' &&
    typeof host.requestProfile === 'function'

  if (complete && !routed) {
    throw new Error('Gateway route inventory unavailable')
  }

  if (routed) {
    try {
      const routes = await host.profileRoutes()

      for (const route of Array.isArray(routes) ? routes : []) {
        const profile = String(route?.targetProfile || route?.profile || '')
        const connectionId = String(route?.connectionId || '')

        if (profile === 'default' && connectionId) {
          targets.add(connectionId)
        }
      }
    } catch (error) {
      // Route inventory unavailable — the active gateway alone still syncs.
      if (complete) {
        throw error
      }
    }
  }

  return [...targets]
}

async function flushGroupChatServerSync(connectionId?: string) {
  if (connectionId === undefined) {
    // Drain every connection with pending work.
    for (const pendingId of [...groupChatSyncPendingByConnection.keys()]) {
      void flushGroupChatServerSync(pendingId)
    }

    return
  }

  const id = String(connectionId || '')

  if (groupChatSyncDisposed || groupChatSyncInFlightConnections.has(id) || !groupChatSyncPendingByConnection.has(id)) {
    return
  }

  // Non-null: the `has(id)` guard directly above is the entry condition.
  const job = groupChatSyncPendingByConnection.get(id)!
  groupChatSyncPendingByConnection.delete(id)
  groupChatSyncInFlightConnections.add(id)

  try {
    const remoteState = await groupChatRemoteSnapshot(job)
    // The local snapshot carries the durable disband memory, so every publish
    // re-tombstones a mirror whose original tombstone push was lost.
    const local = groupChatSyncSnapshot(groupChatRoomsFor(remoteState.hosting), groupChatTombstones)
    const writeRevision = remoteState.revision + 1

    const snapshot = mergeGroupChatSyncSnapshots(
      fenceGroupChatRead(remoteState.snapshot, remoteState.readStarted),
      local,
      {
        // A room with an id that is not in this gateway's publish changes nothing there.
        changedRooms: job.changedRooms?.filter(key => !key.startsWith('id:') || local.rooms[key]),
        deletedRooms: retiredGroupKeys(job.deletedRooms, normalizeGroupChatSyncSnapshot(remoteState.snapshot).rooms),
        writeRevision
      }
    )

    // Reconnect/startup reconciliation often discovers that the gateway
    // already holds the exact merged projection. Avoid advancing a revision
    // merely because a view reopened.
    if (
      !(job.changedRooms || []).length &&
      !(job.deletedRooms || []).length &&
      groupChatSyncPayloadEqual(snapshot, remoteState.raw)
    ) {
      await readBackGroupChats(id, remoteState)
      groupChatSyncRetryCounts.delete(id)

      return
    }

    const configureParams: {
      name: string
      ui_meta: Record<string, GroupChatSyncSnapshot>
      ui_meta_expected_revisions?: Record<string, number>
    } = {
      name: 'default',
      ui_meta: {
        [GROUP_CHAT_SYNC_META_KEY]: snapshot
      }
    }

    if (remoteState.supportsCas) {
      configureParams.ui_meta_expected_revisions = {
        [GROUP_CHAT_SYNC_META_KEY]: remoteState.revision
      }
    }

    const result = await groupChatSyncRequest<{
      applied?: { ui_meta?: boolean; ui_meta_revisions?: Record<string, number> }
    }>(job, 'profiles.configure', configureParams)

    if (result?.applied?.ui_meta !== true) {
      throw new Error('Gateway rejected group chat ui_meta')
    }

    if (
      remoteState.supportsCas &&
      Number(result?.applied?.ui_meta_revisions?.[GROUP_CHAT_SYNC_META_KEY] || 0) !== writeRevision
    ) {
      throw new Error('Gateway did not advance group chat ui_meta revision')
    }

    const confirmedState = await groupChatRemoteSnapshot(job)

    if (remoteState.supportsCas && confirmedState.revision < writeRevision) {
      throw new Error('Group chat ui_meta revision missing after read-back')
    }

    await readBackGroupChats(id, confirmedState)
    groupChatSyncRetryCounts.delete(id)
  } catch {
    if (!groupChatSyncDisposed) {
      const retries = Number(groupChatSyncRetryCounts.get(id) || 0) + 1

      // A gateway that was REMOVED (not just flaky) has no route anymore and
      // would otherwise retry forever. Give up after the backoff ladder tops
      // out; local storage remains authoritative and a future reconnect of
      // that gateway re-seeds it via the gateway-transition pull/publish.
      if (retries > 8) {
        groupChatSyncRetryCounts.delete(id)

        return
      }

      groupChatSyncPendingByConnection.set(id, mergeGroupChatSyncJobs(groupChatSyncPendingByConnection.get(id), job))
      groupChatSyncRetryCounts.set(id, retries)

      if (typeof setTimeout === 'function' && !groupChatSyncRetryTimers.has(id)) {
        groupChatSyncRetryTimers.set(
          id,
          setTimeout(() => {
            groupChatSyncRetryTimers.delete(id)
            void flushGroupChatServerSync(id)
          }, groupChatSyncBackoff(id))
        )
      }
    }
  } finally {
    groupChatSyncInFlightConnections.delete(id)

    if (groupChatSyncPendingByConnection.has(id) && !groupChatSyncRetryTimers.has(id) && !groupChatSyncDisposed) {
      void flushGroupChatServerSync(id)
    }
  }
}

export function stopGroupChatServerSync() {
  groupChatSyncDisposed = true
  groupChatSyncPendingByConnection.clear()

  if (groupChatSyncTimer !== null) {
    clearTimeout(groupChatSyncTimer)
    groupChatSyncTimer = null
  }

  for (const timer of groupChatSyncRetryTimers.values()) {
    clearTimeout(timer)
  }

  groupChatSyncRetryTimers.clear()
  groupChatSyncRetryCounts.clear()
}

/** Debounced, pull-merge-write server mirror, fanned out to every reachable
 *  default-profile gateway. Local storage keeps the complete orchestration
 *  log; ui_meta is a bounded cross-client projection per gateway, each with
 *  its own CAS revision stream. */
export function scheduleGroupChatServerSync(
  all: Record<string, GroupChat> = $groupChats.get(),
  {
    allowEmpty = false,
    changedRooms = [],
    deletedRooms = []
  }: { allowEmpty?: boolean; changedRooms?: string[]; deletedRooms?: (OldCopy | string)[] } = {}
) {
  // Browser shells provide timers; source-level VM tests and older embedded
  // hosts may not. Room persistence must never break the surrounding gateway
  // lifecycle when the optional mirror cannot be scheduled.
  if (typeof setTimeout !== 'function') {
    return
  }

  const snapshot = groupChatSyncSnapshot(all)

  // A newly installed Desktop has no local room cache. Publishing that empty
  // state on hydrate/reconnect would erase a valid mirror produced elsewhere.
  // Only an explicit final-room disband is allowed to clear the projection.
  if (Object.keys(snapshot.rooms).length === 0 && !allowEmpty) {
    return
  }

  if (groupChatSyncTimer !== null) {
    clearTimeout(groupChatSyncTimer)
  }

  // Queue on the ACTIVE gateway synchronously (tests and older hosts have no
  // async route inventory), then widen to every reachable gateway before the
  // debounce fires.
  const activeId = String(groupChatSyncConnectionId() || '')

  const queueFor = (connectionId: string, coalesced?: GroupChatSyncJob) => {
    const id = String(connectionId || '')
    const retryTimer = groupChatSyncRetryTimers.get(id)

    if (retryTimer !== undefined) {
      clearTimeout(retryTimer)
      groupChatSyncRetryTimers.delete(id)
    }

    groupChatSyncPendingByConnection.set(
      id,
      mergeGroupChatSyncJobs(groupChatSyncPendingByConnection.get(id), {
        connectionId: id,
        allowEmpty: Boolean(allowEmpty || coalesced?.allowEmpty),
        changedRooms: [
          ...new Set([
            ...(coalesced?.changedRooms || []),
            ...changedRooms.map(name => groupChatRoomKey(name, all[name]))
          ])
        ],
        deletedRooms: [...new Set([...(coalesced?.deletedRooms || []), ...deletedRooms])]
      })
    )
  }

  queueFor(activeId)
  groupChatSyncTimer = setTimeout(() => {
    groupChatSyncTimer = null
    void groupChatSyncTargetConnections()
      .then(targets => {
        // An ordinary update inside the debounce window replaces the timer,
        // so secondaries must inherit the active job's coalesced intent —
        // a disband's deletedRooms included — or the tombstone lands on the
        // active gateway only (#105275).
        const coalesced = groupChatSyncPendingByConnection.get(activeId)

        for (const target of targets) {
          if (String(target || '') !== activeId) {
            queueFor(target, coalesced)
          }
        }
      })
      .catch(() => undefined)
      .then(() => flushGroupChatServerSync())
  }, 350)
}

export function handleSessionsGatewayTransition() {
  // A gateway swap invalidates any in-flight room drive: bump every room's
  // epoch so running loops bail at their next member boundary.
  const rooms = {
    ...$groupChats.get()
  }

  for (const name of Object.keys(rooms)) {
    rooms[name] = {
      ...rooms[name],
      epoch: (rooms[name].epoch || 0) + 1,
      running: false
    }
  }

  $groupChats.set(rooms)
  // Pull before re-publishing so a reconnect or source swap never lets this
  // client's stale cache hide a room written by another Desktop/mobile client.
  void pullGroupChatServerState()
    .catch(() => false)
    .then(() => dropForeignGroupChats())
    .then(() => scheduleGroupChatServerSync($groupChats.get()))
}

/** Re-arm the mirror after a dispose. `register()` owns this door: an
 *  imported binding cannot be assigned, so the flag's reset crosses the
 *  module edge as an accessor (same pattern as shared.ts's plugin context). */
export function setGroupChatSyncDisposed(disposed: boolean) {
  groupChatSyncDisposed = disposed
}

// ── one room's budget ────────────────────────────────────────────────────────
// Every ceiling a single user send can spend, in one block on purpose: making
// them configurable (per room, or model-aware from config.yaml) is live
// contributor work — #92213 (per-room limits) and #96842 (config + token
// budget) — and both need exactly one seam to hook. Carried over at the same
// values the old plugin.js shipped so neither rebase inherits a behavior
// change on top of a rewrite; deciding the shape of the override belongs to
// those PRs, not to a design-system pass.
export const GROUP_CHAT_MAX_ROUNDS = 3

// #94478 review: continuation rounds are bounded independently of the message cap so a pathological mention chain can't consume the room's whole budget on handoffs.
export const GROUP_CHAT_MAX_MESSAGES = 10
export const GROUP_CHAT_MAX_CONTINUATIONS = 2
// Per-turn room window (#114341 follow-up): a member sees every message since
// its last turn, up to BOTH ceilings — oldest dropped first, the cut named
// exactly. Room lines are short by construction (the rules ask for 1-3
// sentences; user lines average ~100-300 chars), so ~200 entries and ~32k
// characters (~8k tokens; budgets are String.length code units, not bytes)
// bite at about the same place for ordinary traffic; the char budget is
// what keeps a prompt bounded when the lines are long. One body is cut to
// LINE_CHARS (mark: '… [truncated]') rather than evicting whole messages, so
// a single giant paste costs a quarter of the window, not all of it, while a
// multi-paragraph member result still lands intact.
export const GROUP_CHAT_HISTORY_LIMIT = 200
export const GROUP_CHAT_HISTORY_CHARS = 32_000
export const GROUP_CHAT_HISTORY_LINE_CHARS = 8_000
// Room log retained locally: twice the turn window so a member that skipped
// a whole window still receives an exact omitted count, not a clamped
// watermark and a silently shortened room.
export const GROUP_CHAT_LOG_RETAIN = GROUP_CHAT_HISTORY_LIMIT * 2
// Storage footprint of the retained log. updateGroupChat persists the WHOLE
// room map to localStorage (~5M-char origin quota, a failed setItem is
// swallowed and every later room write is lost with it). Measured on the
// real persist path: 400 uncapped 8k bodies serialise to 3.25M chars, 400
// 64k pastes to 25.6M. Stored bodies are therefore cut to the same
// LINE_CHARS the turn prompt renders (nothing past it ever reaches a member)
// and the log is head-trimmed to a character budget: 8x the turn window, so
// ordinary traffic never hits it and a room of back-to-back pastes stays
// well under a tenth of the quota.
export const GROUP_CHAT_LOG_RETAIN_CHARS = GROUP_CHAT_HISTORY_CHARS * 8
export const GROUP_CHAT_MAX_MEMBERS = 6

/** Transcript form of a room speaker's identity. Friendly identity wins:
 *  a Bot Mode title or a core profile display_name (e.g. default renamed to
 *  "Lucy") labels the speaker everywhere this helper feeds — the "X is
 *  thinking…" working line, the activity feed, and transcript lines — so a
 *  renamed bot never shows up as its raw profile id or a stale "Hermes"
 *  (community report, Aug 21 2026: renamed default still read "Hermes is
 *  thinking…" in group rooms). The untitled primary profile is literally
 *  named "default" — render it as Hermes (matching displayName and the
 *  @hermes handle) so the main agent never loses its name in rooms.
 *
 *  Accepts either a member key (`connectionId::profile`, what the activity
 *  feed records) or a raw profile name (legacy rooms, the round prompt).
 *  Bot meta is persisted under the route-qualified key (botMetaKey), so a
 *  keyed caller resolves through the exact roster row + botRosterMeta — the
 *  same pipeline the Bots tab renders — and a raw name resolves the same
 *  way when exactly one roster row carries it. Same-named members that
 *  resolve to the same label get their connection label appended, so two
 *  failing `default`s are never one anonymous "Hermes" — judged against the
 *  ROOM's seats when the caller names the room (#94869: a room whose only
 *  `reviewer` is local reads plain "Reviewer" however many other connections
 *  expose one), against the whole roster otherwise. A key with no roster row
 *  ($lastRoster is empty until the Bots pane mounts; the owning connection
 *  may be gone) still resolves through the route-keyed meta and the profile
 *  segment — a keyed caller never renders the raw key. */
export function groupSpeakerLabel(name?: null | string, group?: null | string) {
  const trimmed = (name || '').trim()

  if (!trimmed) {
    return trimmed
  }

  const roster = $lastRoster.get()
  const rows: RosterRow[] = Array.isArray(roster) ? roster.filter(Boolean) : []
  const meta = $botMeta.get()
  const friendly = (bot: RosterRow) => displayName(bot, botRosterMeta(bot, meta))

  const exact = rows.find(bot => botRosterKey(bot) === trimmed)

  if (exact) {
    const label = friendly(exact)
    const seats = group ? new Set(($groupChats.get()[group]?.members || []).map(botRosterKey)) : null
    const peers = seats?.size ? rows.filter(bot => seats.has(botRosterKey(bot))) : rows
    const twin = peers.some(bot => bot !== exact && bot.name === exact.name && friendly(bot) === label)

    return twin ? `${label} · ${exact.connectionLabel || exact.connectionId}` : label
  }

  const boundary = trimmed.indexOf('::')

  if (boundary !== -1) {
    const connection = trimmed.slice(0, boundary)
    const profile = trimmed.slice(boundary + 2)
    // Exact key only: the bare `profile` key is a single-source record and
    // names whichever machine wrote it, never this connection's bot.
    const title = String(meta?.[trimmed]?.title || '').trim()
    const label = title || (profile.toLowerCase() === 'default' ? 'Hermes' : profile)

    // Another connection still exposes this name: keep them tellable apart.
    return rows.some(bot => bot.name === profile) ? `${label} · ${connection}` : label
  }

  // A raw `default` names the ACTIVE gateway's primary profile — it must
  // never borrow a remote default's identity, so only a local row counts.
  const isDefault = trimmed.toLowerCase() === 'default'
  const named = rows.filter(bot => bot.name === trimmed && !(isDefault && (bot.remoteSource || bot.sourceScoped)))

  if (named.length === 1) {
    return friendly(named[0])
  }

  // Legacy rungs for names the roster cannot place: a bare-keyed Bot Mode
  // title (single-source rosters only — once rows are connection-scoped the
  // bare key cannot say which machine it named), then the local row's
  // display_name, then default → Hermes.
  const scoped = rows.some(bot => bot.sourceScoped || bot.remoteSource)
  const title = scoped ? '' : String(meta?.[trimmed]?.title || '').trim()

  if (title) {
    return title
  }

  const row = rows.find(bot => bot.name === trimmed && !bot.remoteSource && !bot.sourceScoped)
  const renamed = typeof row?.display_name === 'string' ? row.display_name.trim() : ''

  if (renamed) {
    return renamed
  }

  return isDefault ? 'Hermes' : trimmed
}

/** Trim a room log + its watermarks to the retained window, keeping
 *  watermark indices consistent with the trimmed array. Runs on every
 *  updateGroupChat, i.e. right before the room map is persisted: entries are
 *  bounded by count AND by stored characters (each body cut to the prompt's
 *  LINE_CHARS, then the oldest dropped until the log fits the char budget). */
export function trimGroupChatLog(
  log: GroupMessage[],
  watermarks: Record<string, number>,
  limit = GROUP_CHAT_LOG_RETAIN,
  chars = GROUP_CHAT_LOG_RETAIN_CHARS
) {
  const capped = log.map(entry =>
    entry.text.length > GROUP_CHAT_HISTORY_LINE_CHARS
      ? { ...entry, text: compactGroupChatSyncText(entry.text, GROUP_CHAT_HISTORY_LINE_CHARS).text }
      : entry
  )

  let total = 0
  let keep = 0

  for (let i = capped.length - 1; i >= 0 && keep < limit; i--) {
    total += capped[i].text.length

    if (keep && total > chars) {
      break
    }

    keep++
  }

  if (keep >= log.length) {
    return {
      log: capped,
      watermarks
    }
  }

  const drop = log.length - keep
  const trimmed: Record<string, number> = {}

  for (const [name, index] of Object.entries(watermarks || {})) {
    trimmed[name] = Math.max(0, index - drop)
  }

  return {
    log: capped.slice(drop),
    watermarks: trimmed
  }
}

interface UpdateGroupChatOptions {
  sync?: boolean
}

/** Number of an edit of the name, members or settings: above every copy this Desktop has read, so a copy that
 *  no edit reaches any more (its machine is not certain) never undoes it. */
export const groupChatEdited = (room: GroupChat) => Math.max(0, Number(room.syncRevision || 0)) + 1

/** Mutate one group's room state through the atom + persist the durable part. */
export function updateGroupChat(
  group: string,
  mutate: (room: GroupChat) => GroupChat,
  { sync = true }: UpdateGroupChatOptions = {}
) {
  const all = {
    ...$groupChats.get()
  }

  const current = all[group] || {
    log: [],
    watermarks: {},
    epoch: 0,
    running: false
  }

  const next = mutate({
    ...current,
    log: [...current.log],
    watermarks: {
      ...current.watermarks
    }
  })

  const bounded = trimGroupChatLog(next.log, next.watermarks)
  next.log = bounded.log
  next.watermarks = bounded.watermarks
  all[group] = next
  $groupChats.set(all)

  void persistGroupChatRooms(all)

  if (sync) {
    scheduleGroupChatServerSync(all, {
      changedRooms: [group]
    })
  }

  return next
}

/** A #93129 member hold as this file mints it. `GroupHold` models only the
 *  two fields that survive a reload; the live stamp also records WHICH user
 *  message, in which thread, put the member on hold. */
export interface GroupHoldStamp extends GroupHold {
  byMessageId?: null | string
  thread?: null | string
}

/** The room record as the coordination engine handles it: `GroupChat` plus
 *  runtime-only turn/cancellation state. Like `running`/`epoch` these fields
 *  never persist, so they have no place in the durable shape. Holds carry the
 *  fuller live stamp. */
export interface GroupChatRoom extends GroupChat {
  holds?: Record<string, GroupHoldStamp>
  /** Epoch minted by the latest explicit Stop action. A turn dispatched under
   *  an older epoch is cancelled even when sticky hold detection is disabled. */
  stoppedEpoch?: number
  turn?: GroupMember | null
}

/** Toggle automatic text-to-hold detection for one room. Turning it off also
 *  releases existing sticky holds; already-consumed messages remain queued
 *  and are delivered on each member's next visible turn. */
export function setGroupChatHoldDetection(group: string, enabled: boolean) {
  return updateGroupChat(group, (room: GroupChatRoom) => ({
    ...room,
    holdDetection: enabled,
    syncRevision: groupChatEdited(room),
    ...(enabled ? {} : { holds: {} })
  }))
}

/** Set or clear a group chat's room picture (small data URL, normalized by
 *  the same pipeline as bot avatars). Persists with the room record. */
export function setGroupChatImage(group: string, image: null | string | undefined) {
  updateGroupChat(group, (room: GroupChatRoom) => ({
    ...room,
    image: image || null,
    syncRevision: groupChatEdited(room)
  }))
}

function groupChatEntryId(): string {
  return randomUuid()
}

/** The agent loop's "(empty)" terminal sentinel (empty_response_exhausted) is
 *  a FAILURE marker, never bot text. Mirror gateway/run.py's user-friendly
 *  substitution so the room log never shows the raw sentinel. */
const GROUP_EMPTY_SENTINEL = '(empty)'

const GROUP_EMPTY_FRIENDLY =
  '⚠️ The model returned no response after processing tool results. ' +
  'This can happen with some models — try again or rephrase your question.'

function normalizeGroupChatText(text: string): string {
  const trimmed = String(text || '').trim()

  return trimmed === GROUP_EMPTY_SENTINEL ? GROUP_EMPTY_FRIENDLY : trimmed
}

export function appendGroupChatEntry(
  group: string,
  from: GroupMessageAuthor,
  text: string,
  thread?: null | string,
  images?: Attachment[]
): GroupMessage {
  const priorLog = ($groupChats.get()[group] || {}).log || []
  const lastEntry = priorLog[priorLog.length - 1]

  const entry: GroupMessage = {
    id: groupChatEntryId(),
    // Strictly after the tail: the gateway mirror merge re-sorts the log by
    // `at` (id breaks ties), and watermarks are log INDICES. Two rows in one
    // millisecond (or a clock step back) would come back shuffled — a user
    // follow-up landing under a member's watermark is lost, or a reply moved
    // past it is fed back as news and re-drives the member.
    at: Math.max(Date.now(), Number(lastEntry?.at || 0) + 1),
    from,
    // Stored bodies share the prompt's per-line cap (see trimGroupChatLog);
    // cutting here too keeps the duplicate-echo guard comparing like with like.
    text: compactGroupChatSyncText(normalizeGroupChatText(text), GROUP_CHAT_HISTORY_LINE_CHARS).text,
    thread: thread || 'legacy'
  }

  if (Array.isArray(images) && images.length) {
    // [{ name, data }] — data URLs. Persisted with the room log so reloads
    // keep showing what the members were shown.
    entry.images = images
  }

  // #93127 insurance: a residual double-append path (stale loop + fresh
  // loop both committing the same member reply) lands back-to-back and
  // byte-identical. Drop the echo instead of flooding the room. User
  // entries and non-adjacent repeats are never touched.
  if (isDuplicateGroupAppend(lastEntry, from, entry.text, entry.thread)) {
    return lastEntry
  }

  updateGroupChat(group, (room: GroupChatRoom) => {
    room.log.push(entry)

    return room
  })

  // Needs-you: a member addressing @user badges the group header.
  if (from.kind === 'member' && /@user\b/i.test(entry.text)) {
    $groupNeedsYou.set({
      ...$groupNeedsYou.get(),
      [group]: true
    })
  }

  return entry
}

/** Fresh room identity for a group. Independent of the editable display
 *  name: a disbanded-and-recreated group mints a new roomId even when the
 *  display name is identical, so member sessions never resume by title. */
export function mintGroupRoomId(): string {
  return `r${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 7)}`
}

/** Unique display name for a NEW group. Collisions get a " 2", " 3", …
 *  suffix; the BASE is truncated (never the joined string), so a 64-char
 *  base keeps its suffix instead of colliding with the original. */
export function uniqueGroupChatName(base: string, taken: Set<string>): string {
  if (!taken.has(base)) {
    return base
  }

  for (let n = 2; n < 100; n++) {
    const suffix = ` ${n}`
    const candidate = base.slice(0, 64 - suffix.length) + suffix

    if (!taken.has(candidate)) {
      return candidate
    }
  }

  throw new Error('No free name for the group.')
}

// --- room-turn decision helpers (#93127) — pure, unit-tested ---

/** #93127: whether a finished member turn may still commit (append its reply
 *  and advance its watermark). A turn dispatched under an older epoch was
 *  superseded mid-flight by a newer user send — its late result must be
 *  dropped, because the new send's own loop re-drives this member with the
 *  full delta and committing both is exactly the double-delivery bug.
 *
 *  The re-drive premise is only true for a send in the SAME thread (delta
 *  filters are thread-scoped): a cross-thread epoch bump must NOT discard
 *  finished work no fresh loop will regenerate. Callers pass whether a newer
 *  USER entry landed in this thread since dispatch; the default (true)
 *  preserves the conservative drop when the caller can't tell. */
export function shouldCommitMemberTurn(epochAtDispatch: number, currentEpoch: number, newerUserEntryInThread = true) {
  if (epochAtDispatch === currentEpoch) {
    return true
  }

  return !newerUserEntryInThread
}

/** #93127 insurance: byte-identical member echo detection. TRUE only when
 *  the immediately-preceding log entry has the same author (kind + name +
 *  source), same thread, and identical text, within a short recency window —
 *  a residual double-append fires back-to-back; two legitimately identical
 *  replies hours apart (or with anything in between) are never dropped. */
const GROUP_DUPLICATE_APPEND_WINDOW_MS = 10 * 60 * 1000

function isDuplicateGroupAppend(
  lastEntry: GroupMessage | undefined,
  from: GroupMessageAuthor,
  text: string,
  thread: null | string | undefined,
  now = Date.now()
): boolean {
  if (!lastEntry || !from || from.kind !== 'member' || lastEntry.from?.kind !== 'member') {
    return false
  }

  if (String(lastEntry.from?.name || '') !== String(from.name || '')) {
    return false
  }

  if (String(lastEntry.from?.source || '') !== String(from.source || '')) {
    return false
  }

  if (String(lastEntry.thread || 'legacy') !== String(thread || 'legacy')) {
    return false
  }

  if (now - (lastEntry.at || 0) > GROUP_DUPLICATE_APPEND_WINDOW_MS) {
    return false
  }

  return String(lastEntry.text || '') === String(text || '').trim()
}

// --- end room-turn decision helpers ---

export function groupThreadOf(entry: GroupMessage): string {
  return entry?.thread || 'legacy'
}

export function mintGroupThreadId(): string {
  return `t${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 7)}`
}

// Pre-thread logs (hydrated from storage) get synthetic thread ids: a user
// entry after a real lull starts one, so multi-turn tasks stay whole instead
// of splitting on every follow-up.
const GROUP_THREAD_GAP_MS = 15 * 60000

export function assignLegacyThreads(log: GroupMessage[]): GroupMessage[] {
  let current: null | string = null
  let n = 0

  return (log || []).map((entry, i) => {
    if (entry?.thread) {
      current = null

      return entry
    }

    const prev = log[i - 1]
    const lull = !prev || (entry.at || 0) - (prev.at || 0) > GROUP_THREAD_GAP_MS

    if (!current || (entry.from?.kind === 'user' && lull)) {
      current = `legacy-${n++}`
    }

    return {
      ...entry,
      thread: current
    }
  })
}
