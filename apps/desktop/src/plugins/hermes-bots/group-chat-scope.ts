/**
 * Which gateways a Desktop-driven group chat's mirror may live on.
 *
 * The `hermes-bots-groups` ui_meta mirror is a display copy for gateway
 * clients (mobile, other Desktops). A room belongs on a gateway only when
 * that gateway hosts one of the room's members: copying it anywhere else
 * hands a private room to whoever else connects there (a team's shared
 * agent reached through Portal auto-connect, a colleague's remote gateway).
 *
 * Identity is the gateway's install_id, the one token every Desktop agrees
 * on (connection ids and labels are each Desktop's own names). Members
 * mirrored by older builds carry no install_id; for those, a profile with
 * the member's name on that gateway is the evidence, except `default`,
 * which every gateway has and so proves nothing.
 */

import type { GroupMember, RosterRow } from './types'

export interface GatewayHosting {
  installId: string
  profiles: ReadonlySet<string>
}

type ProfilesListResult = { install_id?: unknown; profiles?: Partial<RosterRow>[] } | null | undefined

/** Hosting facts from one gateway's `profiles.list` answer. */
export function gatewayHosting(result: ProfilesListResult): GatewayHosting {
  const profiles = new Set<string>()

  for (const row of Array.isArray(result?.profiles) ? result.profiles : []) {
    for (const name of [row?.name, ...(Array.isArray(row?.previous_names) ? row.previous_names : [])]) {
      if (typeof name === 'string' && name) {
        profiles.add(name)
      }
    }
  }

  return { installId: typeof result?.install_id === 'string' ? result.install_id : '', profiles }
}

export function memberHostedOn(member: Partial<GroupMember> | null | undefined, gateway: GatewayHosting): boolean {
  const name = String(member?.name || '')

  if (member?.installId && gateway.installId) {
    return member.installId === gateway.installId
  }

  return Boolean(name) && name !== 'default' && gateway.profiles.has(name)
}

export function roomHostedOn(room: { members?: Partial<GroupMember>[] } | null | undefined, gateway: GatewayHosting) {
  return (Array.isArray(room?.members) ? room.members : []).some(member => memberHostedOn(member, gateway))
}

/** A room this Desktop only ever received from a mirror (no member seated
 *  here) whose members live on none of the gateways it reaches: a copy that
 *  leaked to a shared gateway, not a room the user is part of. */
export function isForeignMirroredRoom(
  room: { members?: Partial<GroupMember>[] } | null | undefined,
  gateways: readonly GatewayHosting[]
) {
  const members = Array.isArray(room?.members) ? room.members : []

  return (
    members.length > 0 &&
    members.every(member => member?.remoteSource) &&
    !gateways.some(gateway => roomHostedOn(room, gateway))
  )
}
