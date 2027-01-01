/**
 * Which gateways a Desktop-driven group chat's mirror may live on.
 *
 * The `hermes-bots-groups` ui_meta mirror is a display copy for gateway
 * clients (mobile, other Desktops). A room belongs on a gateway only when
 * that gateway runs one of the room's members: copying it anywhere else
 * hands a private room to whoever else connects there (a team's shared
 * agent reached through Portal auto-connect, a colleague's gateway).
 *
 * Turns and what this Desktop WRITES to a gateway need proof (`memberProvenAt`). What it keeps of a
 * gateway's own mirror does not. Evidence there that gateway G runs member M, strongest first:
 *  1. install_id: the gateway's own identity, the same on every Desktop.
 *  2. connection id: only for a room driven on THIS Desktop, and only for
 *     members this Desktop seated. A member copied in from another Desktop's
 *     mirror (`mirrored`) carries that Desktop's names for its connections
 *     (every Desktop calls its own machine `local`), so it never counts.
 *  3. a served profile with M's name on G, except `default`, which every
 *     gateway has and so proves nothing.
 */

import { groupSessionMemberKey } from './group-membership'
import type { GroupChat, GroupMember, RosterRow } from './types'

export interface GatewayHosting {
  /** This Desktop's id for the gateway. */
  connectionId: string
  installId: string
  profiles: ReadonlySet<string>
}

type ProfilesListResult = { install_id?: unknown; profiles?: Partial<RosterRow>[] } | null | undefined
type Seated = { members?: Partial<GroupMember>[] } & Partial<Pick<GroupChat, 'sessionOwners' | 'sessions' | 'watermarks'>>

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

/** Nothing here is this Desktop's own: another Desktop's group chat that is only shown, or an empty place in
 *  the list. What a mirror holds of it is then the newer truth. */
export function onlyShownHere(room: (Seated & Partial<Pick<GroupChat, 'log'>>) | null | undefined) {
  const members = Array.isArray(room?.members) ? room.members : []

  return !drivenHere(room) && members.every(member => member?.mirrored) && (members.length > 0 || !room?.log?.length)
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

/** Agents of an untagged (single-device) roster are keyed by bare name. */
const scopedMember = (key: string) => (key.includes('::') ? key : `local::${key}`)

/** The names the agent behind a live row answers to. */
export const servedAgents = (bot?: RosterRow) => bot && [bot.targetProfile || bot.route?.targetProfile || bot.name, ...(bot.previous_names || [])]

/** Older group chats saved no install id with a member, but its replies name the machine they came from. They
 *  carry a label, not the connection, so they prove nothing while a namesake shares that label. */
function lastReplyFrom(member: GroupMember, room: Partial<GroupChat> | undefined, talked: string[]) {
  const label = member.connectionLabel || member.connectionId
  const own = `${member.connectionId || 'local'}::${member.name}`
  const labels = new Map((room?.members || []).map(seat => [`${seat.connectionId || 'local'}::${seat.name}`, seat.connectionLabel || seat.connectionId]))

  const shared = [...labels.keys(), ...talked].some(key =>
    key !== own && key.endsWith(`::${member.name}`) && (labels.get(key) ?? label) === label)

  return shared ? undefined : (room?.log || []).filter(({ from }) =>
    from.kind === 'member' && from.gateway && from.name === member.name && from.source === label).at(-1)?.from.gateway
}

/** Connection ids are only this Desktop's names for machines: the same one can reach another machine on
 *  another Desktop, or after it was changed. A member is certain when its saved install id AND served agent
 *  are the connected ones. Without an id to compare, only when the person placed it here, or this Desktop has
 *  already talked to this very agent over that connection in this group chat, never to another one there.
 *  `machine` is what the connection reaches now, `agents` the names its agent answers to. */
export function memberProvenAt(member: GroupMember, machine: Partial<GatewayHosting> & { agents?: string[] }, room?: Partial<GroupChat>): boolean {
  const connection = member.connectionId || 'local'
  const own = `${connection}::${member.name}`
  const owner = Object.entries(room?.sessionOwners || {}).find(([key]) => scopedMember(groupSessionMemberKey(key)) === own)?.[1]
  const agent = member.targetProfile || owner?.route?.targetProfile || member.name

  if (machine.agents && !machine.agents.includes(agent)) {return false}

  // Watermarks are `<thread>::<member key>` and outlive an expired session.
  const talked = [
    ...Object.keys(room?.sessions || {}).map(groupSessionMemberKey),
    ...Object.keys(room?.watermarks || {}).map(key => key.slice(key.indexOf('::') + 2))
  ].map(scopedMember)

  // A saved id that the machine does not confirm just now is no proof.
  if (member.installId) {return member.installId === machine.installId}
  const repliedFrom = lastReplyFrom(member, room, talked)

  if (repliedFrom && machine.installId) {return repliedFrom === machine.installId}

  if (connection !== (machine.connectionId || 'local')) {return false}

  if (member.placed || talked.includes(own)) {return true}

  // This computer is always `local` here, so an own group chat needs no talk with each of its agents.
  return !member.mirrored && connection === 'local' && (talked.length > 0 || !room?.log?.length)
}

/** What proves this Desktop's own seat, kept when a gateway's compact copy of it lacks that. */
export function ownProof(own: GroupMember | undefined, copy: GroupMember): Partial<GroupMember> {
  const agent = copy.targetProfile || copy.route?.targetProfile

  if (!own || (own.installId && copy.installId && own.installId !== copy.installId) ||
    (agent && agent !== (own.targetProfile || own.route?.targetProfile || own.name))) {return {}}

  return JSON.parse(JSON.stringify({ installId: own.installId, placed: own.placed, targetProfile: own.targetProfile }))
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

/** The room as the mirror on `gateway` should carry it: a member this
 *  Desktop places there by connection gets that gateway's install_id, so
 *  other Desktops can tell where the room belongs. */
export function stampMemberHosts<T extends Partial<GroupChat>>(room: T, gateway: GatewayHosting): T {
  if (!gateway.installId) {
    return room
  }

  return {
    ...room,
    members: (room.members || []).map(member =>
      !member?.installId && memberProvenAt(member, gateway, room)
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
