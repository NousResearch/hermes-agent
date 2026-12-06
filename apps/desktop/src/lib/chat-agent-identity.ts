import type { DesktopAgentRoster } from '@/global'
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

function profileTitle(profile: string, profiles: readonly ProfileInfo[], roster: DesktopAgentRoster | null | undefined) {
  const local = profiles.find(candidate => candidate.name === profile)

  if (local) {
    return (local.bot_title || '').trim() || profileLabel(local)
  }

  const remote = roster?.agents.find(agent => agent.profile === profile)
  const meta = remote?.profileMetadata

  return (meta?.title || '').trim() || (meta?.display_name || '').trim() || defaultAgentDisplayName(profile)
}

/**
 * Resolve the agent that owns a listed chat. Canonical Bot Chats are `hidden`
 * and absent from `$sessions`, so this deliberately returns null when no row
 * matches — the plugin's `chat.header.identity` contribution owns those.
 */
export function resolveChatAgent(input: {
  sessionId: string
  sessions: readonly SessionInfo[]
  profiles: readonly ProfileInfo[]
  roster: DesktopAgentRoster | null | undefined
}): ChatAgentIdentity | null {
  const { profiles, roster, sessionId, sessions } = input

  if (!sessionId) {
    return null
  }

  const row = sessions.find(session => sessionMatchesStoredId(session, sessionId))

  if (!row) {
    return null
  }

  const profile = (row.profile || 'default').trim() || 'default'

  return {
    profile,
    connectionId: row.connection_id || null,
    title: profileTitle(profile, profiles, roster)
  }
}
