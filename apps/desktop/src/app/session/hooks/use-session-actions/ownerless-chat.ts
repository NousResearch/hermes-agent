import { isAgentToolsOnlyConnection } from '@hermes/shared'

import { ambientOwnerConnectionId } from '@/api/client'
import { getProfiles, getSession } from '@/hermes'
import { $connectionsRegistry, sshRemoteProfile } from '@/store/connection-registry-state'
import { canLocateChat, type ChatHolders, gatewayRefused, locateChatRows, rememberedAgent } from '@/store/locate-chats'
import { $activeGatewayProfile, $profiles, normalizeProfileKey } from '@/store/profile'
import type { SessionInfo } from '@/types/hermes'

export type StoredSessionProbe =
  | { status: 'found'; session: SessionInfo }
  | { status: 'gone' }
  /** `otherMachineUnanswered`: another saved machine could hold the chat and did not say. */
  | { status: 'inconclusive'; otherMachineUnanswered?: boolean }

/** An explicit session 404. A 5xx, a network failure or a proxy's bare 404 proves nothing. */
export function saysChatIsGone(error: unknown): boolean {
  const message = error instanceof Error ? error.message : String(error ?? '')

  return /\b404\b/.test(message) && /session not found/i.test(message)
}

/** Native Desktop's lookup of a chat nobody named an agent for: the active agent, then each other one. */
async function askEachAgent(
  storedSessionId: string,
  publish: (session: SessionInfo) => void
): Promise<StoredSessionProbe> {
  let allGone = true

  // Direct by-id on the active profile — one row lookup, no list scan. Electron
  // routes an unscoped GET to the primary backend, which may not own the
  // active profile. A 404 there used to skip that profile in the probes below,
  // so the session was never found.
  const activeKey = normalizeProfileKey($activeGatewayProfile.get())

  try {
    const session = await getSession(storedSessionId, activeKey)

    // Older backends can omit `profile`; this request targeted the active
    // profile, so back-fill that rather than caching an unowned row. A present
    // stamp is preserved for backend compatibility.
    session.profile ||= activeKey

    publish(session)

    return { status: 'found', session }
  } catch (error) {
    // Not on the active profile — fall through to the cross-profile probe.
    allGone &&= saysChatIsGone(error)
  }

  // Multi-profile only: probe each remaining profile by id (still one cheap
  // lookup each) rather than pulling every profile's recent sessions. The
  // first hit carries its owning `profile`, which routes the resume to the
  // right backend. The active profile was already tried above.
  const otherProfiles = $profiles
    .get()
    .map(profile => normalizeProfileKey(profile.name))
    .filter(key => key !== activeKey)

  for (const profile of otherProfiles) {
    try {
      const session = await getSession(storedSessionId, profile)

      // Same ownership contract: the DESKTOP profile we explicitly probed is
      // authoritative, whatever the scoped backend stamped (older backends
      // omit the field; a per-profile remote override strips the alias before
      // forwarding, so that backend answers as its own "default").
      session.profile = profile

      publish(session)

      return { status: 'found', session }
    } catch (error) {
      // Not on this profile; try the next.
      allGone &&= saysChatIsGone(error)
    }
  }

  return { status: allGone && $profiles.get().length > 0 ? 'gone' : 'inconclusive' }
}

/** Lookups running now. Tabs restored together share one request instead of trying the active agent each. */
let looking = 0

/**
 * The Webapp's lookup of a chat nobody named an agent for: the agent it was last seen on, else the active
 * one, then all the others in one request. Several agents can hold the same id (a copied or imported agent),
 * so the list order decides whose chat opens. `gone` only when every agent said so and the list is known.
 */
export async function findOwnerlessChat(
  storedSessionId: string,
  publish: (session: SessionInfo) => void
): Promise<StoredSessionProbe> {
  const active = normalizeProfileKey($activeGatewayProfile.get())
  const remembered = rememberedAgent(storedSessionId)
  const asked = new Set<string>()
  let gone = true

  const found = (session: SessionInfo, agent: string): StoredSessionProbe => {
    // Another agent's name is the app's, whatever its backend stamped; the active one keeps its stamp.
    session.profile = agent === active ? session.profile || active : agent
    publish(session)

    return { status: 'found', session }
  }

  /** Undefined to go on with the next agent. */
  const ask = async (agent: string): Promise<StoredSessionProbe | undefined> => {
    asked.add(agent)

    try {
      return found(await getSession(storedSessionId, agent), agent)
    } catch (error) {
      if (gatewayRefused(error)) {
        return { status: 'inconclusive' }
      }

      gone &&= saysChatIsGone(error)

      return undefined
    }
  }

  const left = () =>
    [...new Set([active, ...$profiles.get().map(profile => normalizeProfileKey(profile.name))])].filter(
      agent => !asked.has(agent)
    )

  looking += 1

  try {
    await Promise.resolve()

    if (remembered || looking === 1 || !canLocateChat(storedSessionId)) {
      const probe = await ask(remembered ?? active)

      if (probe) {
        return probe
      }
    }

    let located: ChatHolders | null = null

    // With one agent left to ask, asking it is the lookup.
    if (canLocateChat(storedSessionId) && left().length > (looking > 1 ? 0 : 1)) {
      try {
        located = await locateChatRows(storedSessionId)
      } catch (error) {
        if (gatewayRefused(error)) {
          return { status: 'inconclusive' }
        }
      }
    }

    for (const agent of left()) {
      if (located?.read.has(agent) && !located.holders.has(agent)) {
        continue
      }

      const row = located?.rows.get(agent)
      const probe = row ? found(row, agent) : await ask(agent)

      if (probe) {
        return probe
      }
    }

    // An agent the lookup could not read was asked by id above, unless the app does not list it.
    const allAnswered = [...(located?.unread ?? [])].every(agent => asked.has(agent) && !located?.read.has(agent))

    return { status: gone && allAnswered && $profiles.get().length > 0 ? 'gone' : 'inconclusive' }
  } finally {
    looking -= 1
  }
}

const UNANSWERED: StoredSessionProbe = { status: 'inconclusive', otherMachineUnanswered: true }

/** Looking for a chat starts nothing: a machine not dialed yet, or a sleeping Cloud one, refuses this read. */
const WITHOUT_STARTING_IT = { passive: true }

/**
 * One saved machine, asked for its own list of agents and then each of them by id. The list is the
 * machine's, not the roster's: an SSH or Cloud machine the roster never listed shows one `default` there.
 */
async function askMachine(storedSessionId: string, connectionId: string): Promise<StoredSessionProbe> {
  let agents: string[]

  try {
    // A managed SSH connection pinned to one agent answers as `default`, the name the app lists it
    // under and dials it by: Electron sends the pinned name on the wire.
    agents = sshRemoteProfile(connectionId)
      ? ['default']
      : (await getProfiles({ connectionId }, WITHOUT_STARTING_IT)).profiles.map(profile => profile.name)
  } catch {
    return UNANSWERED
  }

  let gone = agents.length > 0

  for (const profile of agents) {
    try {
      const session = await getSession(storedSessionId, { connectionId, profile }, WITHOUT_STARTING_IT)

      // The machine and agent asked are the owner, whatever the backend stamped.
      session.connection_id = connectionId
      session.profile = profile

      return { status: 'found', session }
    } catch (error) {
      gone &&= saysChatIsGone(error)
    }
  }

  return gone ? { status: 'gone' } : UNANSWERED
}

/**
 * A chat nobody named an owner for was looked up on the machine in front only, and every saved machine
 * calls an agent `default`. Before that answer stands, each other saved machine is asked by id, with
 * reads that start and route nothing. The chat is gone only when every machine said so, and a machine
 * that did not answer, or did not list its agents, proves nothing.
 */
async function askOtherMachines(
  here: StoredSessionProbe,
  storedSessionId: string,
  publish: (session: SessionInfo) => void
): Promise<StoredSessionProbe> {
  if (here.status === 'found') {
    return here
  }

  const front = ambientOwnerConnectionId() ?? 'local'

  const machines = ($connectionsRegistry.get()?.connections ?? []).filter(
    machine => machine.id !== front && !isAgentToolsOnlyConnection(machine)
  )

  const answers = await Promise.all(machines.map(machine => askMachine(storedSessionId, machine.id)))
  const found = answers.find(answer => answer.status === 'found')

  if (found?.status === 'found') {
    publish(found.session)

    return found
  }

  return answers.every(answer => answer.status === 'gone') ? here : UNANSWERED
}

/** Native Desktop's lookup of a chat nobody named an owner for: the machine in front, then the others. */
export async function askEveryMachine(
  storedSessionId: string,
  publish: (session: SessionInfo) => void
): Promise<StoredSessionProbe> {
  return askOtherMachines(await askEachAgent(storedSessionId, publish), storedSessionId, publish)
}
