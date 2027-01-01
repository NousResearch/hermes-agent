/**
 * Who is in a room: the membership keys, the ui_meta group lists each bot
 * carries, and the roster→member descriptor derivation the room engine and
 * the roster UI both read.
 */

import { $botMeta, $lastRoster, botFriendlyNames, botHandle, botMentionTag, botMetaKey, botRosterKey } from './data'
import { $groupChats, groupChatRoomKey } from './group-chat'
import { roomsNamed, sharedGroupName } from './group-chat-identity'
import { memberProvenAt, servedAgents } from './group-chat-scope'
import { botConnectionRoute, botRosterMeta, resolveBotConnectionRoute } from './routing'
import type { BotMeta, GroupChat, GroupMember, GroupMessageAuthor, RosterRow } from './types'

/** Follow the authoritative room record for one async operation. Rename moves
 * the record wholesale (including legacy rooms without a roomId); disband
 * retires this binding permanently, even if the same display name is reused. */
export function followGroupChat(group: string, onRename: (name: string) => void) {
  let live = !$groupChats.get()[group]?.tombstone

  const dispose = $groupChats.listen((rooms, previous) => {
    const prior = previous?.[group]

    if (!live || !prior) {
      return
    }

    const current = rooms[group]

    if (current && !current.tombstone && current.roomId === prior.roomId) {
      return
    }

    const moved = Object.entries(rooms).find(
      ([, room]) => !room.tombstone && (prior.roomId ? room.roomId === prior.roomId : room === prior)
    )

    if (!moved) {
      live = false

      return
    }

    group = moved[0]
    onRename(group)
  })

  return { dispose, isLive: () => live }
}

export function groupWorkspaceOwnerKey(group: string) {
  return `group:${groupChatRoomKey(group, $groupChats.get()[group])}`
}

/** Stable per-member identity inside a group room. Local members keep their
 *  bare name (compat with rooms persisted before cross-connection groups);
 *  remote members get the source-qualified key so `dixie` on the Mini and a
 *  local `dixie` never share watermarks or sessions. */
export function groupMemberKey(member: GroupMember): string {
  return member?.sourceScoped || member?.remoteSource ? botRosterKey(member) : member?.name
}

/** The `from` stamp for a member's appended reply. Every member that knows
 *  its connection carries `source` — local ones included — so a reply
 *  mirrored to another Desktop still names the machine it came from (#94863
 *  D3: an unsourced `default` reply was indistinguishable from the reader's
 *  own `default`). Only members without a connection stay bare. */
export function groupMemberAuthor(member: GroupMember): GroupMessageAuthor {
  const source = member.connectionLabel || member.connectionId

  // `source` is this Desktop's label for the connection; `gateway` is the
  // backend's own install_id, identical on every Desktop that reaches it —
  // the token the self test matches on when both sides carry it.
  return {
    kind: 'member',
    name: member.name,
    ...(source ? { source } : {}),
    ...(member.installId ? { gateway: member.installId } : {})
  }
}

/** Marks a session key as thread-scoped. Pre-thread rooms stored ONE session
 *  per member under the bare `groupMemberKey`, and a source-qualified member
 *  key is itself `<connectionId>::<name>` — so the thread segment needs its
 *  own literal prefix to stay distinguishable from both. */
const GROUP_SESSION_THREAD_PREFIX = 'thread:'

/** Identity of a member's hidden plumbing session INSIDE one thread. Threads
 *  are separate conversations (own log slice, own watermarks — see
 *  `${thread}::${memberKey}` in group-round-members), so they must not share
 *  one backend transcript: thread B resuming thread A's session is how a
 *  member answered B carrying A's context (#90420, #106460). */
export function groupSessionKey(thread: string, member: GroupMember): string {
  return `${GROUP_SESSION_THREAD_PREFIX}${thread || 'legacy'}::${groupMemberKey(member)}`
}

/** The member half of a session key. Bare keys are pre-thread rooms and are
 *  their own member key; the sweep reads owners by member, not by thread. */
export function groupSessionMemberKey(key: string): string {
  if (!key.startsWith(GROUP_SESSION_THREAD_PREFIX)) {
    return key
  }

  const rest = key.slice(GROUP_SESSION_THREAD_PREFIX.length)
  const boundary = rest.indexOf('::')

  return boundary === -1 ? rest : rest.slice(boundary + 2)
}

/** The thread half of a session key; bare (pre-thread) keys belong to the
 *  `legacy` thread, the same name their turns run under. */
export function groupSessionThread(key: string): string {
  if (!key.startsWith(GROUP_SESSION_THREAD_PREFIX)) {
    return 'legacy'
  }

  const rest = key.slice(GROUP_SESSION_THREAD_PREFIX.length)
  const boundary = rest.indexOf('::')

  return (boundary === -1 ? rest : rest.slice(0, boundary)) || 'legacy'
}

/** Whether this member already owns a thread-scoped session anywhere in the
 *  room — i.e. the room has been through the pre-thread migration. */
export function hasThreadScopedGroupSession(sessions: Record<string, unknown>, memberKey: string): boolean {
  return Object.keys(sessions || {}).some(
    key => key.startsWith(GROUP_SESSION_THREAD_PREFIX) && groupSessionMemberKey(key) === memberKey
  )
}

/** Serializable immutable owner captured beside every group plumbing session. */
export function groupSessionOwner(member: RosterRow) {
  const route = botConnectionRoute(member)
  const name = String(route?.profile || member?.name || '').trim() || 'default'

  if (!route) {
    return {
      name
    }
  }

  return {
    connectionId: route.connectionId,
    name,
    sourceScoped: true,
    remoteSource: route.mode !== 'local',
    route: {
      ...route
    }
  }
}

/** Canonical multi-group read with legacy scalar compatibility. Profiles that
 *  predate `groups` still fall back to `group`; once the canonical array exists,
 *  it is authoritative. Writes keep `group` as a first-membership projection so
 *  older desktops can still display one room without corrupting the array. */
export function botGroups(meta?: BotMeta | null) {
  const groups: string[] = []
  const seen = new Set<string>()
  const values = Array.isArray(meta?.groups) ? meta.groups : [meta?.group]

  for (const value of values) {
    if (typeof value !== 'string') {
      continue
    }

    const group = value.trim()

    if (group && !seen.has(group)) {
      seen.add(group)
      groups.push(group)
    }
  }

  return groups
}

interface GroupMembershipPatch {
  /** Legacy single-group scalar, kept as a first-membership projection. */
  group: null | string
  groups: string[]
}

/** `bot`: keeps the name on a bot that another room of the same name seats. */
export function groupMembershipPatch(
  meta: BotMeta | null | undefined,
  group: string,
  enabled: boolean,
  bot?: RosterRow
): GroupMembershipPatch {
  const rooms = $groupChats.get()
  const name = sharedGroupName(String(group || '').trim(), rooms[group])
  let groups = botGroups(meta)

  if (enabled || (bot && seatedInNamesake(group, bot))) {
    if (name && !groups.includes(name)) {
      groups = [...groups, name]
    }
  } else {
    groups = groups.filter(existing => existing !== name)
  }

  return {
    groups,
    group: groups[0] || null
  }
}

/** Build the exact metadata cleanup for a room disband. The rendered member
 *  list is only a presentation snapshot and can already be empty on a remote
 *  connection while bot metadata still names the room. Durable room members
 *  and the full roster recover source-qualified owners; every remaining
 *  metadata record is still cleared locally, but an unresolved scoped key is
 *  never guessed into a server route. */
export function groupDisbandMetadataPlan(
  group: string,
  members: RosterRow[],
  room: GroupChat,
  roster: RosterRow[],
  metaByName: Record<string, BotMeta>
) {
  const owners = new Map<string, RosterRow>()
  const patches = new Map<string, GroupMembershipPatch>()
  const shared = sharedGroupName(group, room)

  const rememberOwner = (owner: RosterRow, required = false) => {
    if (!owner?.name) {
      return
    }

    let key: string

    try {
      key = botMetaKey(owner)
    } catch {
      return
    }

    const meta = metaByName?.[key] || botRosterMeta(owner, metaByName) || {}

    if (!required && !isSeatedByName(group, owner, meta)) {
      return
    }

    if (!owners.has(key)) {
      owners.set(key, owner)
    }

    patches.set(key, groupMembershipPatch(meta, group, false, owner))
  }

  for (const owner of members || []) {
    rememberOwner(owner, true)
  }

  for (const owner of room?.members || []) {
    rememberOwner(owner, true)
  }

  for (const owner of roster || []) {
    rememberOwner(owner)
  }

  // Metadata itself is the final source of a metadata-only `0 bots` row.
  // Clear every record that names the room even when its exact server owner is
  // temporarily absent from the roster. Known owners still get a routed
  // profiles.configure write below; unknown scoped records remain local-only.
  // With another room of this name such a record may be that room's.
  for (const [key, meta] of Object.entries(namesakes(group).length ? {} : metaByName || {})) {
    if (botGroups(meta).includes(shared)) {
      patches.set(key, groupMembershipPatch(meta, group, false))
    }
  }

  return {
    owners,
    patches
  }
}

/** Group chats that should hold a roster row: every group named in bot meta
 *  (local members) plus every room record that still has stored members or
 *  log — cross-connection rooms whose members can't ride bot-meta. */
export function groupChatNames(metaByName: Record<string, BotMeta>, rooms: Record<string, GroupChat>) {
  // A name that is only the real name of a room kept here under another one is that room.
  const shared = new Set(Object.values(rooms || {}).map(room => room?.sharedName))
  const names = new Set(knownGroups(metaByName).filter(name => rooms?.[name] || !shared.has(name)))

  for (const [name, room] of Object.entries(rooms || {})) {
    if (room?.tombstone) {
      continue
    }

    if ((Array.isArray(room?.members) && room.members.length) || (Array.isArray(room?.log) && room.log.length)) {
      names.add(name)
    }
  }

  return [...names]
}

/** Names of REAL rooms in the atom — disband tombstones excluded. Feeds the
 *  create/rename collision sets so a just-disbanded name is immediately
 *  reusable even while an in-flight drive's tombstone still holds its key. */
export function liveGroupChatNames() {
  return Object.entries($groupChats.get())
    .filter(([, room]) => !room?.tombstone)
    .map(([name]) => name)
}

/** Millisecond timestamp of a room's newest log entry (0 for a silent room) —
 *  the group's recency key, competing in the same ordering as bot rows. */
export function groupLastActivity(room?: GroupChat | null) {
  const log = Array.isArray(room?.log) ? room.log : []

  return log.length ? log[log.length - 1].at || 0 : 0
}

/** The live row for a seat, marked when its machine is not certain. An id that could not be read just now is
 *  no contradiction: the seat keeps the saved one, and its turn asks the machine (`seatRefused`). */
function provenRow(bot: RosterRow, seat: GroupMember | undefined, room: GroupChat | undefined): RosterRow {
  const installId = bot.installId || seat?.installId

  // A healed legacy name was already matched to this row.
  const agents = !seat || seat.name === bot.name ? servedAgents(bot) : undefined

  const member: GroupMember = { ...(seat ?? { ...bot, installId: undefined }), name: bot.name }

  if (!memberProvenAt(member, { agents, connectionId: bot.connectionId, installId }, room)) {
    return { ...bot, unproven: { seat } }
  }

  return seat?.placed || installId !== bot.installId
    ? ({ ...bot, installId, placed: seat?.placed } as GroupMember)
    : bot
}

/** Seat a group's member roster: local bots whose meta names the group, plus
 *  the room record's stored descriptors (remote members can't ride bot-meta).
 *  Prefers the LIVE roster row for a stored descriptor when present. */
export function groupChatMemberBots(
  group: string,
  roster: RosterRow[],
  metaByName: Record<string, BotMeta>,
  /** A component passes its subscribed value, or the compiler keeps the seats of an older record. */
  rooms: Record<string, GroupChat> = $groupChats.get()
): RosterRow[] {
  const room = rooms[group]
  const stored = room?.members || []
  const seats = new Map(stored.map(seat => [botRosterKey(rowOfSeat(group, seat, roster, rooms)), seat]))

  // A group name in an agent's metadata alone is no proof: another machine's agent can be in a group chat of
  // the same name, so it is asked about. With such a group chat here, the name seats nobody.
  const local = (namesakes(group, rooms).length ? [] : roster || [])
    .filter(
      bot =>
        botGroups(botRosterMeta(bot, metaByName)).includes(sharedGroupName(group, room)) &&
        !room?.unseated?.includes(botRosterKey(bot))
    )
    .map(bot => provenRow(bot, seats.get(botRosterKey(bot)), room))

  const seated = new Set(local.map(botRosterKey))
  const remote: RosterRow[] = []

  for (const descriptor of stored) {
    // Legacy descriptors can carry a FRIENDLY name as `name` (older builds
    // persisted display names — #92794: `name: '大司命'` for slug `taiyi`).
    // Key-matching alone then seats the descriptor as a ghost NEXT TO its own
    // live row ("4 bots" in a 2-bot room), and anything that passes ghost
    // identity onward targets a profile that does not exist on disk.
    // Normalize first: a same-connection roster row whose friendly names
    // include the descriptor's name IS this member. The next persistence
    // pass (durableGroupChatMembers writes from the seated roster) rewrites
    // the stored descriptor to the slug, so the repair is self-healing.
    const resolved = rowOfSeat(group, descriptor, roster, rooms)
    const key = botRosterKey(resolved)

    if (seated.has(key)) {
      continue
    }

    seated.add(key)
    // A selected-but-offline ghost intentionally carries only enough identity
    // to paint the roster. Never let it replace the room's durable descriptor,
    // which owns the full handle/title used by mentions and remote sync.
    const live = (roster || []).find(bot => !bot?.ghost && botRosterKey(bot) === key)
    remote.push(live ? provenRow(live, descriptor, room) : resolved)
  }

  return [...local, ...remote]
}

/** Other rooms here with the real name of this one. While there is one, only the stored member list seats a bot: `groups[]` holds a name. */
const namesakes = (group: string, rooms = $groupChats.get()) =>
  roomsNamed(sharedGroupName(group, rooms[group]), rooms, group)

const isInStoredList = (group: string, bot: RosterRow) =>
  groupChatMemberBots(group, $lastRoster.get(), {}).some(seat => botRosterKey(seat) === botRosterKey(bot))

export const seatedInNamesake = (group: string, bot: RosterRow) =>
  namesakes(group).some(name => isInStoredList(name, bot))

/** Whether the bot's `groups[]` seats it in this room. */
export function isSeatedByName(group: string, bot: RosterRow, meta: BotMeta | null | undefined) {
  return (
    botGroups(meta).includes(sharedGroupName(group, $groupChats.get()[group])) &&
    (!namesakes(group).length || isInStoredList(group, bot))
  )
}

/** The one live row on the machine the seat names, whatever its connection is called here. */
function rowOfInstall(member: GroupMember, roster: RosterRow[]) {
  const rows = (roster || []).filter(
    bot =>
      !bot.ghost &&
      member.installId &&
      bot.installId === member.installId &&
      bot.name === member.name &&
      servedAgents(bot)?.includes(member.targetProfile || member.name)
  )

  return rows.length === 1 ? rows[0] : null
}

/** The row a stored member of this room is shown as. When its connection is gone (a machine that was added again
 *  has a new one), that is the agent of its name that still names the room: never proven by that, so it is asked about. */
export function rowOfSeat(group: string, seat: GroupMember, roster: RosterRow[], rooms = $groupChats.get()): RosterRow {
  const has = (rows: RosterRow[], bot: RosterRow) => rows.some(row => botRosterKey(row) === botRosterKey(bot))
  const row = rowOfInstall(seat, roster) || resolveLegacyMemberDescriptor(seat, roster)
  const stored = rooms[group]?.members || []

  if (
    has(roster, row) ||
    namesakes(group, rooms).length ||
    stored.some(other => other !== seat && other.name === seat.name && !has(roster, other))
  ) {
    return row
  }

  return (
    roster.find(
      bot =>
        !bot.ghost &&
        bot.name === seat.name &&
        !has(stored, bot) &&
        !rooms[group]?.unseated?.includes(botRosterKey(bot)) &&
        botGroups(botRosterMeta(bot, $botMeta.get())).includes(sharedGroupName(group, rooms[group]))
    ) || row
  )
}

/** Stored descriptor resolved against the live roster when its `name` is not a real slug (#92794). Exact matches pass through; unmatched keys re-try by friendly name, then previous profile names (#110200) — unresolvable ones return as-is, visible-but-degraded ghosts never used as a `profile:` target. */
function resolveLegacyMemberDescriptor(descriptor: RosterRow, roster: RosterRow[]): RosterRow {
  const rows = roster || []

  if (rows.some(bot => botRosterKey(bot) === botRosterKey(descriptor))) {
    return descriptor
  }

  const wanted = String(descriptor?.name || '')
    .trim()
    .toLowerCase()

  if (!wanted) {
    return descriptor
  }

  // Connection scope: a descriptor WITH a connectionId only matches rows on
  // that connection (two `default`s on different machines must never merge).
  // A descriptor WITHOUT one predates connection scoping entirely — those
  // rooms only ever contained this machine's bots, so local (non-remote)
  // rows are the legal candidate set.
  const descriptorConnection = String(descriptor?.connectionId || '')

  const candidates = rows.filter(bot => {
    if (bot?.ghost) {
      return false
    }

    return descriptorConnection ? String(bot?.connectionId || '') === descriptorConnection : !bot?.remoteSource
  })

  const match = candidates.find(
    bot =>
      // Case-drifted slug ('Testbot' persisted for profile 'testbot') …
      String(bot?.name || '')
        .trim()
        .toLowerCase() === wanted ||
      // … or a friendly name persisted as `name` ('大司命' for 'taiyi').
      botFriendlyNames(bot).some(
        name =>
          String(name || '')
            .trim()
            .toLowerCase() === wanted
      ) ||
      // … or a profile renamed after the descriptor was persisted: previous_names in profile.yaml re-seats the member under its new identity, self-healing on next persist.
      (Array.isArray(bot?.previous_names) &&
        bot.previous_names.some(
          previous =>
            String(previous || '')
              .trim()
              .toLowerCase() === wanted
        ))
  )

  return match || descriptor
}

/** Persist source-qualified identities for every selected member. The active
 *  source's row may become remote after a connection switch, so retaining it
 *  here is what keeps the same room intact across machines. */
export function durableGroupChatMembers(bots: RosterRow[]): GroupMember[] {
  // A member that is not certain keeps its descriptor; one without gets it without the machine's id, and so stays uncertain.
  return (bots || [])
    .map(row => (row.unproven ? { ...row, installId: undefined } : row))
    .map(bot => {
      if (bot.unproven?.seat) {
        return bot.unproven.seat
      }

      // Persistence pass over the whole seated roster: an orphaned member
      // (connection deleted) keeps its identity and simply persists with no
      // route — the same degraded shape the hydrate annotate produces. The
      // strict throw here would lose the entire room update over one row.
      const route = resolveBotConnectionRoute(bot).route

      // Keep the friendly identity on the stored descriptor: after a
      // connection switch the live roster row may be gone, and renamed-tag
      // mentions must still resolve against the persisted member.
      const title = String(
        botRosterMeta(bot, $botMeta.get())?.title || bot.ui_meta?.['hermes-bots']?.title || bot.title || ''
      ).trim()

      const rawTag = botMentionTag(bot)
      const boundedTag = rawTag && rawTag.length <= 128 ? rawTag : ''

      return {
        name: bot.name,
        handle: boundedTag || botHandle(bot.name, bot) || bot.handle || bot.name,
        // The stored handle alone cannot say why a default is not @hermes, and
        // botHandle re-derives 'hermes' for it: keep the claim, or a room whose
        // live row is gone tells two bots they are both @hermes. A live row
        // (groupChatMemberBots prefers it) recomputes this from the roster.
        ...(bot.hermesHandleTaken
          ? {
              hermesHandleTaken: true
            }
          : {}),
        ...(title
          ? {
              title
            }
          : {}),
        ...(bot.display_name
          ? {
              display_name: bot.display_name
            }
          : {}),
        // Previous profile names ride along so @-mentions using a pre-rename
        // handle still resolve after the descriptor heals to the new slug,
        // even when the live roster row is unreachable (#110200).
        ...(Array.isArray(bot.previous_names) && bot.previous_names.length > 0
          ? {
              previous_names: [...bot.previous_names]
            }
          : {}),
        connectionId: bot.connectionId,
        connectionKind: bot.connectionKind,
        connectionLabel: bot.connectionLabel,
        // The gateway's own identity: the one member token other Desktops can
        // check, which keeps the mirror on the machines a member runs on.
        ...(bot.installId
          ? {
              installId: bot.installId
            }
          : {}),
        // A descriptor another Desktop mirrored in keeps saying so: its
        // connection id is that Desktop's name, not one of ours.
        ...((bot as GroupMember).mirrored
          ? {
              mirrored: true
            }
          : {}),
        ...((bot as GroupMember).placed ? { placed: true } : {}),
        ...(route
          ? {
              route,
              targetProfile: route.targetProfile
            }
          : {}),
        // A swept/annotated member keeps its degraded mark across the rebuild —
        // otherwise the next room send would silently un-mark an orphaned row.
        ...(bot.sourceMissing
          ? {
              sourceMissing: true,
              sourceReachable: false
            }
          : {}),
        remoteSource: true,
        sourceScoped: Boolean(route)
      }
    })
}

/** Existing group names, alphabetical — feeds the Manage-groups dialog. */
export function knownGroups(metaByName: Record<string, BotMeta>) {
  const names = new Set<string>()

  for (const meta of Object.values(metaByName || {})) {
    for (const group of botGroups(meta)) {
      names.add(group)
    }
  }

  return [...names].sort((a, b) =>
    a.localeCompare(b, undefined, {
      sensitivity: 'base'
    })
  )
}
