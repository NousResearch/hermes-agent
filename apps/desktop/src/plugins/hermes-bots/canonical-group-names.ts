import { profileVisibleName } from '@hermes/plugin-sdk'

import { canonicalGroupRequest } from './canonical-groups'
import type { CanonicalGroupRoute, CanonicalRoomMember } from './canonical-groups'
import type { RosterRow } from './types'

function localProfile(member: CanonicalRoomMember): string | undefined {
  if (!member.target) {return member.profile}

  if (member.target.kind !== 'local') {return undefined}

  return typeof member.target.profile === 'string' ? member.target.profile : member.profile
}

export function hasLocalGroupMembers(members: CanonicalRoomMember[]): boolean {
  return members.some(member => localProfile(member) !== undefined)
}

/** Read-only, room-scoped presentation. Never join the foreground's union roster by bare name. */
export async function loadCanonicalGroupNames(route: CanonicalGroupRoute): Promise<ReadonlyMap<string, string>> {
  const snapshot = await canonicalGroupRequest<{ profiles?: RosterRow[] }>(route, 'profiles.list', { include_sessions: false })
    .catch(() => undefined)

  const names = new Map<string, string>()
  for (const profile of snapshot?.profiles ?? []) {
    // An identity-only row is not evidence of a new name. Keep the stored label in this case.
    const name = profileVisibleName({ ...profile, name: '' })
    if (name && name !== profile.name) {names.set(profile.name, name)}
  }

  return names
}

export function projectCanonicalGroupMembers(members: CanonicalRoomMember[], names: ReadonlyMap<string, string>): CanonicalRoomMember[] {
  if (!names.size) {return members}

  return members.map(member => {
    const profile = localProfile(member)
    const display_name = profile === undefined ? undefined : names.get(profile)
    return display_name ? { ...member, display_name, current_display_name: display_name } : member
  })
}
