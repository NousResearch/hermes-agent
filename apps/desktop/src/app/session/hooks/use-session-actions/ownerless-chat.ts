import { getSession } from '@/hermes'
import { canLocateChat, type ChatHolders, gatewayRefused, locateChatRows, rememberedAgent } from '@/store/locate-chats'
import { $activeGatewayProfile, $profiles, normalizeProfileKey } from '@/store/profile'
import type { SessionInfo } from '@/types/hermes'

import type { StoredSessionProbe } from './utils'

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

      const message = error instanceof Error ? error.message : String(error ?? '')
      gone &&= /\b404\b/.test(message) && /session not found/i.test(message)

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

    return { status: gone && located?.complete !== false && $profiles.get().length > 0 ? 'gone' : 'inconclusive' }
  } finally {
    looking -= 1
  }
}
