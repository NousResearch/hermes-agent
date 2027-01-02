import { getSession } from '@/hermes'
import { canLocateChat, type ChatHolders, gatewayRefused, locateChatRows, rememberedAgent } from '@/store/locate-chats'
import { $activeGatewayProfile, $profiles, normalizeProfileKey } from '@/store/profile'
import type { SessionInfo } from '@/types/hermes'

export type StoredSessionProbe = { status: 'found'; session: SessionInfo } | { status: 'gone' | 'inconclusive' }

/** An explicit session 404. A 5xx, a network failure or a proxy's bare 404 proves nothing. */
export function saysChatIsGone(error: unknown): boolean {
  const message = error instanceof Error ? error.message : String(error ?? '')

  return /\b404\b/.test(message) && /session not found/i.test(message)
}

/** Native Desktop's lookup of a chat nobody named an agent for: the active agent, then each other one. */
export async function askEachAgent(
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
