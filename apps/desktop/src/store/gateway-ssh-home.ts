import { jsonRpcErrorReason, registryBackendScopeKey } from '@hermes/shared'

import { refusesParams } from '@/api/method-wire-rules'
import { $connectionsRegistry } from '@/store/connection-registry-state'

// An SSH machine whose Hermes gateway is running hands out one attachment per agent dialed: a
// `gateway tickets --serve` process there (~160 MB) plus an ssh channel here. Reading every agent of
// a 13-agent machine in the background therefore cost it over a gigabyte at launch (#171694). That
// gateway answers for every agent it serves on ONE socket when a request names the agent, so the
// background reads and the bot relay's mailbox calls below travel on the machine's default agent.
// An agent the user opens, and everything a conversation needs, keeps its own attachment.
const HOME_PROFILE = 'default'

const HOME_METHODS = new Set([
  'bot_relay.outbox.drain',
  'bot_relay.reply',
  'bot_relay.roster.sync',
  'inbox.list',
  'profiles.list',
  'projects.list',
  'projects.project_sessions',
  'projects.tree',
  'subagent.roster'
])

// `<scope>\0<method>` the default agent's gateway would not answer for: an agent with a gateway of
// its own (`gateway.standalone`), or a gateway too old to take `profile` on that method.
const refused = new Set<string>()

const refusalKey = (connectionId: null | string, profile: string, method: string) =>
  `${registryBackendScopeKey(connectionId, profile)}\u0000${method}`

const refusedAgent = (connectionId: null | string, profile: string): boolean =>
  [...HOME_METHODS].some(method => refused.has(refusalKey(connectionId, profile, method)))

function sshAgent(connectionId: null | string, profile: string): boolean {
  const row =
    profile === HOME_PROFILE ? undefined : $connectionsRegistry.get()?.connections.find(c => c.id === connectionId)

  // A pinned `remoteProfile` serves every Desktop agent as that one profile: nothing to share.
  return row?.kind === 'ssh' && !row.remoteProfile
}

/** The agent of *connectionId* whose socket answers background reads about *profile*. */
export function backgroundReadProfile(connectionId: null | string, profile: string): string {
  return sshAgent(connectionId, profile) && !refusedAgent(connectionId, profile) ? HOME_PROFILE : profile
}

/**
 * Ask the machine's default agent for *profile*'s answer through *ask*. Null when the request must
 * take *profile*'s own route: not such a machine or method, or its gateway refused the agent.
 */
export async function askSshHome<T>(
  connectionId: null | string,
  profile: string,
  method: string,
  params: Record<string, unknown>,
  ask: (home: string, params: Record<string, unknown>) => Promise<T>
): Promise<{ result: T } | null> {
  if (
    !HOME_METHODS.has(method) ||
    (params.profile !== undefined && params.profile !== profile) ||
    !sshAgent(connectionId, profile) ||
    refused.has(refusalKey(connectionId, profile, method))
  ) {
    return null
  }

  try {
    return { result: await ask(HOME_PROFILE, { ...params, profile }) }
  } catch (error) {
    if (jsonRpcErrorReason(error) !== 'profile_mismatch' && !refusesParams(error)) {
      throw error
    }

    refused.add(refusalKey(connectionId, profile, method))

    return null
  }
}

/** Test seam. */
export function resetSshHomeRefusals(): void {
  refused.clear()
}
