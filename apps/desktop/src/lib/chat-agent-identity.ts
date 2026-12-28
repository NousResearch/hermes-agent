import type { DesktopAgentRoster, DesktopConnectionsRegistry } from '@/global'
import { connectionMachineName, isMachineDisplayName } from '@/lib/machine-label'
import { defaultAgentDisplayName, profileLabel } from '@/store/profile'
import { sessionMatchesStoredId } from '@/store/session'
import type { ProfileInfo, SessionInfo } from '@/types/hermes'

/** The agent a chat belongs to, as a floating chip shows it. */
export interface ChatAgentIdentity {
  /** Owning profile name (the identity the settings route takes). */
  profile: string
  /** Registry connection serving the profile, null for this machine. */
  connectionId: null | string
  /** The name a person reads for that agent. */
  title: string
}

/** How many agents the user has, across every registered gateway. The fleet
 *  roster is the union view; the active gateway's profile list is the
 *  fallback while the roster is still loading (or unavailable). */
export function chatAgentCount(
  profiles: readonly ProfileInfo[],
  roster: DesktopAgentRoster | null | undefined
): number {
  return Math.max(profiles.length, roster?.agents.length ?? 0)
}

function rosterTitle(agent: DesktopAgentRoster['agents'][number] | undefined) {
  const meta = agent?.profileMetadata

  return (meta?.title || '').trim() || (meta?.display_name || '').trim()
}

/**
 * The name a person reads for the profile. A remote row's agent must be
 * matched by BOTH connection and profile: every machine has a `default`
 * profile, and the active gateway's `$profiles` cannot answer for another
 * machine that shares the name.
 */
function profileTitle(
  profile: string,
  connectionId: null | string,
  profiles: readonly ProfileInfo[],
  roster: DesktopAgentRoster | null | undefined,
  activeConnectionId: null | string
) {
  // The machine a row lives on names its untitled default agent ("Spark"), when its roster
  // source carries a real name; "This device" and raw addresses keep the generic "Hermes".
  const machineLabel = roster?.sources.find(
    source => source.connectionId === (connectionId ?? activeConnectionId)
  )?.label

  // A row from another gateway: only that machine's agent names it. Every
  // machine has a `default` profile, so a bare profile-name match would hand
  // back an identically-named agent from the active gateway instead.
  if (connectionId && connectionId !== activeConnectionId) {
    const remote = roster?.agents.find(agent => agent.connectionId === connectionId && agent.profile === profile)

    return rosterTitle(remote) || defaultAgentDisplayName(profile, machineLabel)
  }

  // This machine's own row: its profile list is the name source of truth.
  const local = profiles.find(candidate => candidate.name === profile)

  if (local) {
    return (local.bot_title || '').trim() || profileLabel(local, machineLabel)
  }

  const rosterConnectionId = connectionId ?? activeConnectionId
  const fallback = roster?.agents.find(
    agent => agent.profile === profile && (!rosterConnectionId || agent.connectionId === rosterConnectionId)
  )

  return (
    rosterTitle(fallback || roster?.agents.find(agent => agent.profile === profile)) ||
    defaultAgentDisplayName(profile, machineLabel)
  )
}

/** An agent as "name (machine)", or its name alone on a machine with no real name. An untitled
 *  default agent keeps "Hermes" here, since the machine it would otherwise be named after follows.
 *  *ownerLabel* is the name Bot Mode published, which a relayed roster row can lack. */
export function agentNameWithMachine(input: {
  activeConnectionId: null | string
  browserHost: string
  connectionId: null | string
  ownerLabel?: string
  profile: string
  profiles: readonly ProfileInfo[]
  registry: DesktopConnectionsRegistry | null
  roster: DesktopAgentRoster | null
}): string {
  const { activeConnectionId, browserHost, connectionId, ownerLabel, profile, profiles, registry, roster } = input

  const profileName = profileTitle(
    profile,
    connectionId,
    profiles.map(row => (row.display_name_from_machine ? { ...row, display_name: '' } : row)),
    roster && { ...roster, sources: [] },
    activeConnectionId
  )

  const machine = connectionMachineName({
    browserHost,
    connectionId,
    connections: registry?.connections,
    isActiveConnection: connectionId === activeConnectionId,
    sources: roster?.sources
  })

  const machineName = isMachineDisplayName(machine) ? machine!.trim() : ''
  const name = ownerLabel && ownerLabel !== machineName ? ownerLabel : profileName

  return machineName ? `${name} (${machineName})` : name
}

/** Owner route fallback for tabs whose session row is not listed yet (e.g. drafts). */
export interface ChatTabOwnerFallback {
  connectionId?: null | string
  profile: string
  targetProfile?: string
}

/**
 * Resolve the agent that owns a chat tab, checking listed rows first and falling
 * back to the tab's owner route or draft target when no row is listed yet.
 */
export function resolveChatTabAgent(input: {
  activeConnectionId?: null | string
  fallbackOwner?: ChatTabOwnerFallback | null
  profiles: readonly ProfileInfo[]
  roster: DesktopAgentRoster | null | undefined
  sessionId: null | string
  sessions: readonly SessionInfo[]
}): ChatAgentIdentity | null {
  const { activeConnectionId = null, fallbackOwner, profiles, roster, sessionId, sessions } = input

  if (sessionId) {
    const listed = resolveChatAgent({ activeConnectionId, profiles, roster, sessionId, sessions })

    if (listed) {
      return listed
    }
  }

  const rawProfile = fallbackOwner?.targetProfile || fallbackOwner?.profile || ''
  const profile = rawProfile.trim()

  if (!profile) {
    return null
  }

  const connectionId = fallbackOwner?.connectionId || null

  return {
    connectionId,
    profile,
    title: profileTitle(profile, connectionId, profiles, roster, activeConnectionId)
  }
}

/**
 * Resolve the agent that owns a listed chat. Canonical Bot Chats are `hidden`
 * and absent from `$sessions`, so this deliberately returns null when no row
 * matches — the plugin's `chat.header.identity` contribution owns those.
 */
export function resolveChatAgent(input: {
  activeConnectionId?: null | string
  sessionId: string
  sessions: readonly SessionInfo[]
  profiles: readonly ProfileInfo[]
  roster: DesktopAgentRoster | null | undefined
}): ChatAgentIdentity | null {
  const { activeConnectionId = null, profiles, roster, sessionId, sessions } = input

  if (!sessionId) {
    return null
  }

  const row = sessions.find(session => sessionMatchesStoredId(session, sessionId))

  if (!row) {
    return null
  }

  const profile = (row.profile || 'default').trim() || 'default'
  const connectionId = row.connection_id || null

  return {
    profile,
    connectionId,
    title: profileTitle(profile, connectionId, profiles, roster, activeConnectionId)
  }
}
