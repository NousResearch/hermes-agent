/**
 * Which gateways a Desktop-driven group chat's mirror may live on.
 *
 * The `hermes-bots-groups` ui_meta mirror is a display copy for gateway
 * clients (mobile, other Desktops). A room belongs on a gateway only when
 * that gateway runs one of the room's members: copying it anywhere else
 * hands a private room to whoever else connects there (a team's shared
 * agent reached through Portal auto-connect, a colleague's gateway).
 *
 * Evidence that gateway G runs member M, strongest first:
 *  1. install_id: the gateway's own identity, the same on every Desktop.
 *  2. connection id: only for a room driven on THIS Desktop, and only for
 *     members this Desktop seated. A member copied in from another Desktop's
 *     mirror (`mirrored`) carries that Desktop's names for its connections
 *     (every Desktop calls its own machine `local`), so it never counts.
 *  3. a served profile with M's name on G, except `default`, which every
 *     gateway has and so proves nothing. A name G's profile only HAD
 *     (`previous_names`) keeps a room G already holds in sync, but never
 *     brings it a new one (`hostedByPastNameOnly`).
 */

import type { GroupChat, GroupMember, GroupMessage, RosterRow } from './types'

export interface GatewayHosting {
  /** This Desktop's id for the gateway. */
  connectionId: string
  installId: string
  /** Names its profiles have or had. */
  profiles: ReadonlySet<string>
  currentProfiles: ReadonlySet<string>
}

type ProfilesListResult = { install_id?: unknown; profiles?: Partial<RosterRow>[] } | null | undefined
type Seated = { members?: Partial<GroupMember>[] } & Partial<Pick<GroupChat, 'sessionOwners' | 'sessions' | 'watermarks'>>

/** Hosting facts from one gateway's `profiles.list` answer. */
export function gatewayHosting(result: ProfilesListResult, connectionId: string): GatewayHosting {
  const profiles = new Set<string>()
  const currentProfiles = new Set<string>()

  // The Webapp's gateway lists installed profiles it does not serve.
  for (const row of (Array.isArray(result?.profiles) ? result.profiles : []).filter(row => !row?.unserved)) {
    if (typeof row?.name === 'string' && row.name) {
      currentProfiles.add(row.name)
    }

    for (const name of [row?.name, ...(Array.isArray(row?.previous_names) ? row.previous_names : [])]) {
      if (typeof name === 'string' && name) {
        profiles.add(name)
      }
    }
  }

  return { connectionId, installId: typeof result?.install_id === 'string' ? result.install_id : '', profiles, currentProfiles }
}

/** Driven on this Desktop: a member has run a turn here. */
export function drivenHere(room: Seated | null | undefined) {
  return [room?.sessions, room?.watermarks, room?.sessionOwners].some(map => Object.keys(map || {}).length > 0)
}

/** Driven here with every seat placed by this Desktop: its member list is
 *  the room's current membership, not another Desktop's copy. */
export function ownsMembership(room: Seated | null | undefined) {
  const members = Array.isArray(room?.members) ? room.members : []

  return drivenHere(room) && members.length > 0 && members.every(member => !member?.mirrored)
}

function servesName(gateway: GatewayHosting, name: string) {
  return Boolean(name) && name !== 'default' && gateway.profiles.has(name)
}

export function memberHostedOn(member: Partial<GroupMember>, gateway: GatewayHosting, ownNames = false): boolean {
  if (member?.installId && gateway.installId) {
    return member.installId === gateway.installId
  }

  return (ownNames && Boolean(member?.connectionId) && member.connectionId === gateway.connectionId) ||
    servesName(gateway, String(member?.name || ''))
}

export function roomHostedOn(room: Seated | null | undefined, gateway: GatewayHosting) {
  const own = drivenHere(room)

  return (Array.isArray(room?.members) ? room.members : []).some(member => memberHostedOn(member, gateway, own && !member?.mirrored))
}

/** Nothing but a name one of its profiles was renamed away from ties the room to `gateway`. */
function hostedByPastNameOnly(room: Seated | null | undefined, gateway: GatewayHosting) {
  return roomHostedOn(room, gateway) && !roomHostedOn(room, { ...gateway, profiles: gateway.currentProfiles })
}

/** The room as the mirror on `gateway` should carry it: a member this
 *  Desktop places there by connection gets that gateway's install_id, so
 *  other Desktops can tell where the room belongs. */
export function stampMemberHosts<T extends Seated>(room: T, gateway: GatewayHosting): T {
  if (!gateway.installId || !drivenHere(room)) {
    return room
  }

  return {
    ...room,
    members: (room.members || []).map(member =>
      !member?.installId && !member?.mirrored && member?.connectionId && member.connectionId === gateway.connectionId
        ? { ...member, installId: gateway.installId }
        : member
    )
  }
}

/** Provably on none of `gateways`: an install_id none of them has, or a
 *  non-`default` name none of them serves. */
function elsewhere(member: Partial<GroupMember>, gateways: readonly GatewayHosting[]) {
  const name = String(member?.name || '')

  return gateways.every(gateway =>
    member?.installId && gateway.installId
      ? member.installId !== gateway.installId
      : Boolean(name) && name !== 'default' && !gateway.profiles.has(name)
  )
}

/** A room this Desktop only ever displayed (never drove) whose every member
 *  provably runs on none of the gateways it reaches: a copy that leaked to a
 *  shared gateway, not a room the user is part of. */
export function isForeignMirroredRoom(room: Seated | null | undefined, gateways: readonly GatewayHosting[]) {
  const members = Array.isArray(room?.members) ? room.members : []

  return !drivenHere(room) && members.length > 0 && members.every(member => elsewhere(member, gateways))
}

/** Durable room identity for the sync projection. Rooms minted on current
 *  builds carry an immutable roomId; the projection keys rooms by
 *  `id:<roomId>` so rename is a display-name edit, not a distributed
 *  delete+create, and disband tombstones follow the room itself. Legacy
 *  rooms (no roomId) fall back to `name:<name>` keys with the older
 *  revision-gated tombstone semantics. */
export function groupChatRoomKey(name: string, room: GroupChat) {
  return typeof room?.roomId === 'string' && room.roomId ? `id:${room.roomId}` : `name:${String(name)}`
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

interface Mirror {
  deleted?: Record<string, number>
  rooms: Record<string, { log?: GroupMessage[] }>
}

/** This Desktop's rooms a past profile name alone ties to the gateway and that
 *  its `mirror` does not hold: any gateway may once have had an agent of
 *  that name. Nothing about them is written there or taken from there. */
export function withheldRooms(rooms: Record<string, GroupChat>, mirror: Mirror, hosting: GatewayHosting, renamed: Record<string, string> = {}) {
  const holds = (name: string, room: GroupChat) => {
    const key = groupChatRoomKey(name, room)

    // An id tombstone names this very room: it was held, and disbanded.
    if (mirror.rooms[key] || (room.roomId && mirror.deleted?.[key] !== undefined)) {
      return true
    }

    if (room.roomId) {
      return false
    }

    // Renamed before this publish: its copy is under an earlier name. A shared line tells it from another room of that name.
    const lines = new Set((room.log || []).map(groupChatSyncEntryKey))

    return earlierGroupNames(name, renamed).some(old => {
      const copy = mirror.rooms[`name:${old}`]

      return copy && (!copy.log?.length || copy.log.some(entry => lines.has(groupChatSyncEntryKey(entry))))
    })
  }

  return new Set(Object.entries(rooms)
    .filter(([name, room]) => hostedByPastNameOnly(room, hosting) && !holds(name, room)).map(([name]) => name))
}

export function earlierGroupNames(name: string, renamed: Record<string, string>) {
  const names: string[] = []

  for (let old = renamed[name]; old && !names.includes(old); old = renamed[old]) {
    names.push(old)
  }

  return names
}
