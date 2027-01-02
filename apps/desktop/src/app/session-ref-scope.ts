import { getProfiles } from '@/api/profiles'
import type { TranscriptOwner } from '@/components/assistant-ui/transcript-owner-context'
import { getSession } from '@/hermes'
import { translateNow } from '@/i18n'
import { isEditableTarget } from '@/lib/keybinds/combo'
import { mapPool } from '@/lib/pool'
import { $connectionsRegistry, sshRemoteProfile } from '@/store/connection-registry-state'
import { $frontedChat, watchOpen } from '@/store/fronted-chat'
import { notify } from '@/store/notifications'
import { normalizeProfileKey } from '@/store/profile'
import { currentUserSessionOpen } from '@/store/session-open-intent'
import { canOpenSessionOwner } from '@/store/session-owner-open'
import { isSessionOwnerRoute, type SessionOwnerRoute } from '@/store/session-request-router'
import { knownOwnerForSession } from '@/store/session-states'

import { openSession, type OpenSessionWorkspaceScope } from './open-session'

/** Longest wait for a machine to say which of its agents have the chat. */
const ANSWER_TIMEOUT_MS = 8_000
const ASKS_AT_ONCE = 4

const sameAgent = (a: string | undefined, b: string) =>
  normalizeProfileKey(a).toLowerCase() === normalizeProfileKey(b).toLowerCase()

/** The agent that answers on this route. An SSH connection pinned to one agent answers every name as that one. */
const servedAgent = (route: SessionOwnerRoute) =>
  sshRemoteProfile(route.connectionId) || route.targetProfile || route.profile

/** The agents of a machine that a link can mean: the named one, or all it lists. A pinned connection has one,
 *  which the app's own lists call `default`. */
async function agentsOn(connectionId: string, profile?: string): Promise<SessionOwnerRoute[]> {
  const pinned = sshRemoteProfile(connectionId)

  if (pinned) {
    return !profile || sameAgent(profile, pinned) ? [{ connectionId, profile: 'default', targetProfile: pinned }] : []
  }

  const names = profile ? [profile] : (await getProfiles({ connectionId })).profiles.map(agent => agent.name)

  if (!names.length) {
    throw new Error('The machine lists no agents')
  }

  return [...new Set(names.map(normalizeProfileKey))].map(agent => ({ connectionId, profile: agent }))
}

/** The app's own spelling of a confirmed owner: an open tab can name the agent by its connection's alias. */
function appRoute(sessionId: string, route: SessionOwnerRoute): SessionOwnerRoute {
  const known = knownOwnerForSession(sessionId)

  return isSessionOwnerRoute(known) &&
    known.connectionId === route.connectionId &&
    sameAgent(servedAgent(known), servedAgent(route))
    ? known
    : route
}

/** The answer, or undefined when there is none in time. */
function inTime<T>(answer: Promise<T>): Promise<T | undefined> {
  return Promise.race([
    answer.catch(() => undefined),
    new Promise<undefined>(resolve => setTimeout(() => resolve(undefined), ANSWER_TIMEOUT_MS))
  ])
}

const NO_CHAT =
  /\b404\b.*(session not found|profile '[^']*' does not exist)|\b503\b.*session store is not initialized/is

// The app itself refuses a dial to a missing agent, without a status.
const NO_AGENT =
  /^(?:Error invoking remote method '[^']*': )?(?:Error: )?(?:The remote Hermes )?Profile ['"]([^'"]+)['"] (?:does not exist|no longer exists)\b/i

/** Whether that agent has the chat; undefined without an answer. A machine without the agent has not, and
 *  neither has an agent that never had a chat. */
function hasChat(sessionId: string, route: SessionOwnerRoute): Promise<boolean | undefined> {
  return getSession(sessionId, route).then(
    () => true,
    (error: unknown) => {
      const message = error instanceof Error ? error.message : String(error)
      const missing = NO_AGENT.exec(message)?.[1]

      return NO_CHAT.test(message) || (missing && sameAgent(missing, route.profile)) ? false : undefined
    }
  )
}

/** The agents of a machine that have the chat. Undefined when one of them gives no answer. */
async function holdersOn(
  connectionId: string,
  sessionId: string,
  profile?: string
): Promise<SessionOwnerRoute[] | undefined> {
  const routes = await agentsOn(connectionId, profile)
  const answers = await mapPool(routes, ASKS_AT_ONCE, route => hasChat(sessionId, route))

  return answers.includes(undefined) ? undefined : routes.filter((_, index) => answers[index])
}

/**
 * Where an `@session:` link opens. The link names no machine, and two machines can hold the same id, so it opens
 * only when it is certain which chat is meant. `source` is the owner of the agent that wrote the link: its own
 * machine comes first. A link a person wrote has none: receiving it says nothing about where the chat is. Then
 * every machine is asked now, in the same way, and exactly one chat must turn up; what the app remembers is no
 * answer. Undefined leaves a single machine to the normal resolution. Null: not certain, so nothing may open.
 */
export async function sessionRefScope(
  sessionId: string,
  source: null | TranscriptOwner | undefined,
  profile?: string
): Promise<null | OpenSessionWorkspaceScope | undefined> {
  const machines = ($connectionsRegistry.get()?.connections ?? []).filter(entry => !entry.agentToolsOnly)

  if (machines.length < 2 && (!source || !machines.length || machines[0].id === source.connectionId)) {
    return undefined
  }

  const open = (ownerRoute: SessionOwnerRoute): OpenSessionWorkspaceScope => ({
    ownerRoute: appRoute(sessionId, ownerRoute),
    workspaceMode: 'sessions'
  })

  if (source) {
    const [route] = await agentsOn(source.connectionId, profile || servedAgent(source))
    const answer = route ? await inTime(hasChat(sessionId, route)) : false

    if (answer !== false) {
      return answer ? open(route) : null
    }
  }

  const found = await Promise.all(machines.map(entry => inTime(holdersOn(entry.id, sessionId, profile))))
  const owners = found.flatMap(routes => routes ?? [])

  return owners.length === 1 && !found.includes(undefined) ? open(owners[0]) : null
}

let latestClick = 0

/** Opens the chat a link names as a tab, or says that it could not. Nothing happens when the user opened
 *  or went to another chat, clicked another link or went on in a text field while the machines were asked. */
export async function openReferencedSession(
  sessionId: string,
  source: null | TranscriptOwner | undefined,
  profile?: string
): Promise<void> {
  const click = ++latestClick
  const opened = currentUserSessionOpen()
  const fronted = $frontedChat.get()
  const watch = watchOpen()
  const scope = await sessionRefScope(sessionId, source, profile)

  const elsewhere = opened !== currentUserSessionOpen() || fronted !== $frontedChat.get()

  if (click !== latestClick || elsewhere || (watch.movedOn && isEditableTarget(document.activeElement))) {
    return
  }

  if (scope === null) {
    notify({ kind: 'error', message: translateNow('desktop.sessionOpenFailed') })
  } else if (!scope || canOpenSessionOwner(sessionId, scope.ownerRoute, true)) {
    // The `tab` intent routes nothing; the visit entry uses the registered live router.
    openSession(sessionId, () => undefined, 'tab', ...(scope ? [scope] : []))
  }
}
