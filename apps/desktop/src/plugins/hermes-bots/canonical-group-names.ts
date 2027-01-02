import { host } from '@hermes/plugin-sdk'
import { useMemo, useSyncExternalStore } from 'react'

import type { CanonicalRoomMember } from './canonical-groups'
import { $botMeta, $lastRoster } from './data'
import { displayName, heldOrRowTitle } from './labels'
import { botRosterMeta, resolveBotConnectionRoute } from './routing'
import type { BotMeta, RosterRow } from './types'

/** Between a peer's own name and the computer it runs on, as `groups.create` saves it (`peerLabel`). */
const MACHINE_SEPARATOR = ' · '

/** The profile a local seat runs as. */
export const seatProfile = (member: CanonicalRoomMember) =>
  typeof member.target?.profile === 'string' && member.target.profile ? member.target.profile : member.profile

/** The live roster row of the agent in a seat. A seat's own profile and handle are the room's to choose, so a
 *  peer is known only by its pinned machine and target profile, a local seat by its profile on the room's connection. */
export function seatedAgent(
  connectionId: string | undefined,
  member: CanonicalRoomMember | undefined,
  roster: readonly RosterRow[]
): RosterRow | undefined {
  if (!member) {return undefined}
  const { target } = member

  if (target?.kind === 'peer') {
    return roster.find(row => row.installId && `install:${row.installId}` === target.installation_id &&
      resolveBotConnectionRoute(row).route?.targetProfile === target.profile)
  }

  if (!connectionId || (target?.kind && target.kind !== 'local')) {return undefined}
  const profile = seatProfile(member)

  return roster.find(row => {
    const { route, status } = resolveBotConnectionRoute(row)
    // Rows of a window with one machine carry no connection: they are that machine's.
    const connection = status === 'not_scoped' ? row.connectionId || host.state?.connectionId?.get?.() || 'local' : route?.connectionId

    return connection === connectionId && (route?.targetProfile ?? row.name) === profile
  })
}

/** The name an agent's owner gave it, as the agent list shows it now; undefined for an agent this window does
 *  not know. A peer keeps the computer its saved label names, so two computers' agents never read alike. */
export function agentMemberName(
  connectionId: string | undefined,
  member: CanonicalRoomMember,
  meta: Record<string, BotMeta>,
  roster: readonly RosterRow[]
): string | undefined {
  const agent = seatedAgent(connectionId, member, roster)
  if (agent?.display_name_from_machine && member.target?.kind !== 'peer' && !heldOrRowTitle(agent, botRosterMeta(agent, meta))) {
    return undefined
  }
  const name = agent && displayName(agent, botRosterMeta(agent, meta))

  if (!name || member.target?.kind !== 'peer') {return name || undefined}
  const saved = member.display_name ?? ''
  const at = saved.lastIndexOf(MACHINE_SEPARATOR)
  const machine = at < 0 ? '' : saved.slice(at + MACHINE_SEPARATOR.length)

  if (!machine) {return name}
  // An agent nobody named reads as its computer here, by the name that has now or had then: its saved label says more.
  const computers = [machine, agent?.connectionLabel?.trim()].map(label => label?.toLowerCase())

  return computers.includes(name.toLowerCase()) ? saved : name + MACHINE_SEPARATOR + machine
}

/** A seat as the room draws it. Only for showing: requests carry the seat as the gateway saved it. */
export interface ShownRoomMember extends CanonicalRoomMember {
  /** The name shown in place of the saved one; `display_name` then says the same. */
  agent_name?: string
  /** The bare name also fits another seat, so the shown one carries the handle. */
  ambiguous?: true
}

/** `Alex (@writer)`, and `Alex (@writer) · Studio` for a peer: the machine stays last, where it is read back. */
function withHandle(name: string, member: CanonicalRoomMember) {
  const at = member.target?.kind === 'peer' ? name.lastIndexOf(MACHINE_SEPARATOR) : -1

  return at < 0 ? `${name} (@${member.handle})` : `${name.slice(0, at)} (@${member.handle})${name.slice(at)}`
}

function subscribeAgentNames(changed: () => void) {
  const stops = [$botMeta.listen(changed), $lastRoster.listen(changed)]

  return () => stops.forEach(stop => stop())
}

/** `members` under their agents' current names, no two alike. Redraws when a name changes, not on every roster refresh. */
export function useShownMembers<Member extends CanonicalRoomMember>(
  connectionId: string | undefined,
  members: readonly Member[]
): (Member & ShownRoomMember)[] {
  const names = useSyncExternalStore(subscribeAgentNames, () => {
    const meta = $botMeta.get()
    const roster = $lastRoster.get()

    return JSON.stringify(members.map(member => agentMemberName(connectionId, member, meta, roster) ?? null))
  })

  return useMemo(() => {
    const known = JSON.parse(names) as (null | string)[]
    const labels = members.map((member, index) => known[index] || member.display_name || member.handle || member.member_id)

    return members.map((member, index) => {
      const name = labels[index].toLowerCase()

      const ambiguous = member.handle && members.some((other, at) => other.handle !== member.handle &&
        (labels[at].toLowerCase() === name || other.handle?.toLowerCase() === name))

      const shown = ambiguous ? withHandle(labels[index], member) : known[index]

      return shown ? { ...member, agent_name: shown, display_name: shown, ...(ambiguous && { ambiguous: true as const }) } : member
    })
  }, [members, names])
}
