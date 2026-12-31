import { getProfiles } from '@/api/profiles'
import type { TranscriptOwner } from '@/components/assistant-ui/transcript-owner-context'
import { getSession } from '@/hermes'
import { translateNow } from '@/i18n'
import { mapPool } from '@/lib/pool'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { $primaryGatewayRoute } from '@/store/gateway-primary-route'
import { notify } from '@/store/notifications'
import { normalizeProfileKey } from '@/store/profile'
import { ownerLookupSessionRows, sessionMatchesStoredId } from '@/store/session'
import { canOpenSessionOwner } from '@/store/session-owner-open'
import { isSessionOwnerRoute, type SessionOwnerRoute } from '@/store/session-request-router'
import { knownOwnerForSession } from '@/store/session-states'

import { openSession, type OpenSessionWorkspaceScope } from './open-session'

/** Longest wait for a machine to say which of its agents have the chat. */
const ANSWER_TIMEOUT_MS = 8_000
const ASKS_AT_ONCE = 4

/** The route the app already remembers for this chat on that machine and agent. */
function rememberedRoute(sessionId: string, connectionId: string, agent: string): SessionOwnerRoute | undefined {
  const primary = $primaryGatewayRoute.get().connectionId
  const owner = knownOwnerForSession(sessionId)

  // A row without a machine is the primary's.
  const routes: SessionOwnerRoute[] = [
    ...(isSessionOwnerRoute(owner) ? [owner] : []),
    ...ownerLookupSessionRows()
      .filter(row => sessionMatchesStoredId(row, sessionId))
      .map(row => ({ connectionId: row.connection_id?.trim() || primary || '', profile: row.profile?.trim() || 'default' }))
  ]

  return routes.find(
    route =>
      route.connectionId === connectionId &&
      normalizeProfileKey(route.targetProfile || route.profile) === normalizeProfileKey(agent)
  )
}

/** The answer, or undefined when there is none in time. */
function inTime<T>(answer: Promise<T>): Promise<T | undefined> {
  return Promise.race([
    answer.catch(() => undefined),
    new Promise<undefined>(resolve => setTimeout(() => resolve(undefined), ANSWER_TIMEOUT_MS))
  ])
}

/** Whether that agent has the chat; undefined without an answer. A machine without the agent has not, and
 *  neither has an agent that never had a chat. */
function hasChat(sessionId: string, route: SessionOwnerRoute): Promise<boolean | undefined> {
  return getSession(sessionId, route).then(
    () => true,
    (error: unknown) =>
      /\b404\b.*(session not found|profile '[^']*' does not exist)|\b503\b.*session store is not initialized/is.test(
        String(error)
      )
        ? false
        : undefined
  )
}

/** The agents of a machine that have the chat: the named one, or all it lists. Undefined when one of them
 *  gives no answer. */
async function holdersOn(
  connectionId: string,
  sessionId: string,
  profile?: string
): Promise<SessionOwnerRoute[] | undefined> {
  const agents = profile ? [profile] : (await getProfiles({ connectionId })).profiles.map(agent => agent.name)
  const routes = agents.map(agent => ({ connectionId, profile: agent }))
  const answers = await mapPool(routes, ASKS_AT_ONCE, route => hasChat(sessionId, route))

  return agents.length && !answers.includes(undefined) ? routes.filter((_, index) => answers[index]) : undefined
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

  const open = (ownerRoute: SessionOwnerRoute): OpenSessionWorkspaceScope => ({ ownerRoute, workspaceMode: 'sessions' })

  if (source) {
    const agent = profile || source.profile

    const here = rememberedRoute(sessionId, source.connectionId, agent)
    const route = here ?? { connectionId: source.connectionId, profile: agent }
    const answer = here ? true : await inTime(hasChat(sessionId, route))

    if (answer !== false) {
      return answer ? open(route) : null
    }
  }

  const found = await Promise.all(machines.map(entry => inTime(holdersOn(entry.id, sessionId, profile))))
  const owners = found.flatMap(routes => routes ?? [])

  return owners.length === 1 && !found.includes(undefined) ? open(owners[0]) : null
}

/** Opens the chat a link names as a tab, or says that it could not. */
export async function openReferencedSession(
  sessionId: string,
  source: null | TranscriptOwner | undefined,
  profile?: string
): Promise<void> {
  const scope = await sessionRefScope(sessionId, source, profile)

  if (scope === null) {
    notify({ kind: 'error', message: translateNow('desktop.sessionOpenFailed') })
  } else if (!scope || canOpenSessionOwner(sessionId, scope.ownerRoute, true)) {
    // The `tab` intent routes nothing; the visit entry uses the registered live router.
    openSession(sessionId, () => undefined, 'tab', ...(scope ? [scope] : []))
  }
}
