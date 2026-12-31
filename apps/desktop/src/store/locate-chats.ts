/**
 * The Webapp's search for a chat whose agent is unknown: a pin, an unsent text or an older tab may keep
 * only a chat id. Asking every agent for every such chat is a burst of misses that a proxy in front of the
 * gateway can take for an attack, so one request asks for all of them, and a refusal ends the search.
 *
 * Native Desktop does not use this: its requests are signed per agent and no proxy counts them.
 */
import { errorMessageOf, isGatewayReauthRequired } from '@hermes/shared'

import { sessionReadOwnerPin } from '@/api/client'
import { canLocateSessions, LOCATE_MAX_ID_LENGTH, LOCATE_MAX_IDS, locateSessions } from '@/api/locate-sessions'
import type { SessionInfo } from '@/types/hermes'

import { $profiles, normalizeProfileKey } from './profile'
import { isSessionOwnerRoute, type SessionOwnerRoute } from './session-request-router'
import { knownOwnerForSession } from './session-states'

export interface ChatHolders {
  holders: ReadonlySet<string>
  /** The agents whose chats were read. */
  read: ReadonlySet<string>
  rows: ReadonlyMap<string, SessionInfo>
  /** The agents that gave no answer, listed here or not: while there is one, nothing is proven gone. */
  unread: ReadonlySet<string>
}

type Located = Map<string, ChatHolders>

const names = (list: readonly string[] = []) => new Set(list.map(normalizeProfileKey))

/** Whether this machine's gateway can be asked for the chat among all its agents at once. */
export const canLocateChat = (id: string): boolean => canLocateSessions() && id.length <= LOCATE_MAX_ID_LENGTH

/** Null when the gateway cannot say after all, so each agent is asked by id. Rejects when it did not answer. */
export async function locateChats(ids: readonly string[], rows = false): Promise<Located | null> {
  const located: Located = new Map()

  for (let start = 0; start < ids.length; start += LOCATE_MAX_IDS) {
    const asked = ids.slice(start, start + LOCATE_MAX_IDS)
    const answer = await locateSessions(asked, rows)

    if (!answer) {
      return null
    }

    const read = names(answer.agents)

    for (const id of asked) {
      located.set(id, {
        holders: names(answer.found[id]),
        read,
        rows: new Map(Object.entries(answer.rows?.[id] ?? {}).map(([agent, row]) => [normalizeProfileKey(agent), row])),
        unread: names(answer.errors.map(error => error.profile))
      })
    }
  }

  return located
}

let batch: null | { answer: Promise<Located | null>; ids: Set<string> } = null

/** One chat with its rows. Chats looked for at the same moment share the request. */
export async function locateChatRows(id: string): Promise<ChatHolders | null> {
  if (!batch) {
    const ids = new Set<string>()

    batch = {
      answer: Promise.resolve().then(() => {
        batch = null

        return locateChats([...ids], true)
      }),
      ids
    }
  }

  batch.ids.add(id)

  return (await batch.answer)?.get(id) ?? null
}

/** The gateway, or a proxy before it, refused to be asked: signed out, blocked, too often, or a web page
 *  for an answer. The next chat or agent gets the same, and asking on can prolong a block. */
export function gatewayRefused(error: unknown): boolean {
  return (
    isGatewayReauthRequired(error) ||
    /^\s*(?:(?:401|403|429)\b|(?:\d{3}:\s*)?<(?:!doctype|html)|hermes api returned html)/i.test(errorMessageOf(error))
  )
}

/** The machine and agent a chat was last seen on, when that is another machine than the one in front. Only
 *  that machine can say the chat is gone. */
export function ownerOnAnotherMachine(id: string): SessionOwnerRoute | undefined {
  const owner = knownOwnerForSession(id)

  return isSessionOwnerRoute(owner) && sessionReadOwnerPin(id).connectionId ? owner : undefined
}

/** The listed agent a chat was last seen on, on the machine in front. */
export function rememberedAgent(id: string): string | undefined {
  const owner = knownOwnerForSession(id)

  if (!isSessionOwnerRoute(owner) || !owner.connectionId.trim() || sessionReadOwnerPin(id).connectionId) {
    return undefined
  }

  const agent = normalizeProfileKey(owner.targetProfile || owner.profile)

  return $profiles.get().some(profile => normalizeProfileKey(profile.name) === agent) ? agent : undefined
}
