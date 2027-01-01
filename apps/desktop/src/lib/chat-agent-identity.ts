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

interface AgentTitleInput {
  /** The page's own host in a browser, whose address is no machine name. */
  browserHost?: string
  /** The agent's machine; null: the one *profiles* was read from. */
  connectionId: null | string
  /** Names this window holds, keyed `connection::profile` (a bare profile when no machine is known). */
  meta?: Readonly<Record<string, { title?: string } | undefined>>
  profile: string
  profiles: readonly ProfileInfo[]
  /** The machine *profiles* was read from, null when it has no id. */
  profilesConnectionId: null | string
  registry?: DesktopConnectionsRegistry | null
  roster: DesktopAgentRoster | null | undefined
}

/**
 * The name a person reads for an agent, for every surface that names a chat's
 * agent. Every machine has a `default` profile, so each source is asked for this
 * agent on ITS machine; when none knows it, the general name stands, never the
 * name of an agent that shares the profile name elsewhere.
 */
export function agentTitle(input: AgentTitleInput): string {
  const { browserHost, meta, profile, profiles, profilesConnectionId, registry, roster } = input
  const machine = input.connectionId ?? profilesConnectionId
  const held = meta?.[machine ? `${machine}::${profile}` : profile]
  const renamed = (held?.title || '').trim()

  if (renamed) {
    return renamed
  }

  // The machine names its untitled default agent ("Spark") when it carries a real
  // name; "This device" and raw addresses keep the generic "Hermes".
  const machineLabel = connectionMachineName({
    browserHost,
    connectionId: machine,
    connections: registry?.connections,
    isActiveConnection: machine === profilesConnectionId,
    sources: roster?.sources
  })

  const listed = machine === profilesConnectionId ? profiles.find(candidate => candidate.name === profile) : undefined

  if (listed) {
    return (listed.bot_title || '').trim() || profileLabel(listed, machineLabel)
  }

  const rows = roster?.agents.filter(agent => agent.connectionId === machine) ?? []
  // A chat names the profile its machine runs, which the roster can list under another name.
  const row = rows.find(agent => agent.profile === profile) ?? rows.find(agent => agent.targetProfile === profile)

  // A record this window holds with no title is a cleared title: the roster's copy is read less
  // often and must not bring the old one back, so only its display name still applies.
  const listedName = held ? (row?.profileMetadata?.display_name || '').trim() : rosterTitle(row)

  return listedName || defaultAgentDisplayName(profile, machineLabel)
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

  const profileName = agentTitle({
    connectionId,
    profile,
    profiles: profiles.map(row => (row.display_name_from_machine ? { ...row, display_name: '' } : row)),
    profilesConnectionId: activeConnectionId,
    roster: roster && { ...roster, sources: [] }
  })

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

/**
 * Resolve the agent that owns a listed chat. Canonical Bot Chats are `hidden`
 * and absent from `$sessions`, so this deliberately returns null when no row
 * matches — the plugin's `chat.header.identity` contribution owns those.
 */
export function resolveChatAgent(
  input: Omit<AgentTitleInput, 'connectionId' | 'profile'> & { sessionId: string; sessions: readonly SessionInfo[] }
): ChatAgentIdentity | null {
  const { sessionId, sessions, ...names } = input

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
    title: agentTitle({ ...names, connectionId, profile })
  }
}
