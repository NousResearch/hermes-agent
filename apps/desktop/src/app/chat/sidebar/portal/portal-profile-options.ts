import { useStore } from '@nanostores/react'
import { useMemo } from 'react'

import type { SessionInfo } from '@/hermes'
import { $fleetRoster } from '@/store/fleet-roster'
import { $profiles, defaultAgentDisplayName, normalizeProfileKey } from '@/store/profile'
import { $sessions } from '@/store/session'

export interface PortalProfileOption {
  /** The normalized profile name — the value `$sidebarProfileFilter` stores. */
  name: string
  /** What the menu shows: the agent's own name where one is known, else the canonical name. */
  label: string
}

interface RosterAgentSource {
  profile: string
  targetProfile?: string
  profileMetadata?: {
    display_name?: string
    title?: string
  }
}

/** The agent names the redesign's filter can select, and what to call them.
 *
 * The universe is every profile a chat can be filed under: the local gateway's own profile
 * list, the fleet roster's agents (by the profile they SERVE — the half of their identity a
 * chat row carries, so the name selects the chats they own), and the profiles of the chats
 * already loaded. Without the loaded rows an agent the roster never named would have no
 * selectable name and its chats could never be singled out.
 *
 * Names, not (machine, profile) pairs: the shared `$sidebarProfileFilter` holds plain profile
 * names, so one selection has to mean the same thing in Classic and in Redesign.
 */
export function portalProfileFilterOptions(sources: {
  agents: readonly RosterAgentSource[]
  profiles: readonly { name: string; display_name?: string }[]
  sessions: readonly SessionInfo[]
}): PortalProfileOption[] {
  const labels = new Map<string, string>()

  const add = (name: string | null | undefined, label?: string) => {
    const key = normalizeProfileKey(name)

    if (!key || labels.has(key)) {
      return
    }

    labels.set(key, label?.trim() || defaultAgentDisplayName(key))
  }

  // Chat rows first: they are the plainest evidence of a profile's name, and a later source
  // may only improve the label, never the key.
  for (const session of sources.sessions) {
    add(session.profile)
  }

  for (const agent of sources.agents) {
    const served = agent.targetProfile || agent.profile

    add(
      served,
      agent.profileMetadata?.title ||
        agent.profileMetadata?.display_name ||
        defaultAgentDisplayName(normalizeProfileKey(served))
    )
  }

  for (const profile of sources.profiles) {
    add(profile.name, profile.display_name || defaultAgentDisplayName(normalizeProfileKey(profile.name)))
  }

  return [...labels]
    .map(([name, label]) => ({ label, name }))
    .sort((a, b) => a.name.localeCompare(b.name))
}

/** The live options for the redesigned filter menu: the roster, the gateway's profiles, and
 *  the chats on screen. */
export function usePortalProfileOptions(): PortalProfileOption[] {
  const roster = useStore($fleetRoster)
  const profiles = useStore($profiles)
  const sessions = useStore($sessions)

  return useMemo(
    () => portalProfileFilterOptions({ agents: roster?.agents ?? [], profiles, sessions }),
    [profiles, roster, sessions]
  )
}
