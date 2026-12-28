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
 *     gateway has and so proves nothing.
 */

import type { GroupChat, GroupMember, RosterRow } from './types'

export interface GatewayHosting {
  /** This Desktop's id for the gateway. */
  connectionId: string
  installId: string
  profiles: ReadonlySet<string>
}

type ProfilesListResult = { install_id?: unknown; profiles?: Partial<RosterRow>[] } | null | undefined
type Seated = { members?: Partial<GroupMember>[] } & Partial<
  Pick<GroupChat, 'sessionOwners' | 'sessions' | 'watermarks'>
>

/** Hosting facts from one gateway's `profiles.list` answer. */
export function gatewayHosting(result: ProfilesListResult, connectionId: string): GatewayHosting {
  const profiles = new Set<string>()

  // The Webapp's gateway lists installed profiles it does not serve.
  for (const row of (Array.isArray(result?.profiles) ? result.profiles : []).filter(row => !row?.unserved)) {
    for (const name of [row?.name, ...(Array.isArray(row?.previous_names) ? row.previous_names : [])]) {
      if (typeof name === 'string' && name) {
        profiles.add(name)
      }
    }
  }

  return { connectionId, installId: typeof result?.install_id === 'string' ? result.install_id : '', profiles }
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

  return (
    (ownNames && Boolean(member?.connectionId) && member.connectionId === gateway.connectionId) ||
    servesName(gateway, String(member?.name || ''))
  )
}

export function roomHostedOn(room: Seated | null | undefined, gateway: GatewayHosting) {
  const own = drivenHere(room)

  return (Array.isArray(room?.members) ? room.members : []).some(member =>
    memberHostedOn(member, gateway, own && !member?.mirrored)
  )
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
