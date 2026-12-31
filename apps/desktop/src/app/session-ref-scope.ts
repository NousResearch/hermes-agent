import type { TranscriptOwner } from '@/components/assistant-ui/transcript-owner-context'
import { getSession } from '@/hermes'
import { translateNow } from '@/i18n'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { $primaryGatewayRoute } from '@/store/gateway-primary-route'
import { notify } from '@/store/notifications'
import { normalizeProfileKey } from '@/store/profile'
import { ownerLookupSessionRows, sessionMatchesStoredId } from '@/store/session'
import { canOpenSessionOwner } from '@/store/session-owner-open'
import { isSessionOwnerRoute, type SessionOwnerRoute } from '@/store/session-request-router'
import { knownOwnerForSession } from '@/store/session-states'

import { openSession, type OpenSessionWorkspaceScope } from './open-session'

/** Longest wait for a machine to say whether it has the chat. */
const ANSWER_TIMEOUT_MS = 8_000

/** The chats of this id the app already lists, one route per machine and agent. A row without a machine is
 *  the primary's. */
function listedOwners(sessionId: string, profile?: string): SessionOwnerRoute[] {
  const primary = $primaryGatewayRoute.get().connectionId
  const owner = knownOwnerForSession(sessionId)
  const owners = new Map<string, SessionOwnerRoute>()

  const routes: SessionOwnerRoute[] = [
    ...(isSessionOwnerRoute(owner) ? [owner] : []),
    ...ownerLookupSessionRows()
      .filter(row => sessionMatchesStoredId(row, sessionId))
      .map(row => ({ connectionId: row.connection_id?.trim() || primary || '', profile: row.profile?.trim() || 'default' }))
  ]

  for (const route of routes) {
    const agent = normalizeProfileKey(route.targetProfile || route.profile)
    const key = JSON.stringify([route.connectionId, agent])

    if (route.connectionId && !owners.has(key) && (!profile || agent === normalizeProfileKey(profile))) {
      owners.set(key, route)
    }
  }

  return [...owners.values()]
}

/** Whether that agent has the chat; undefined without an answer. A machine without the agent has not. */
function hasChat(sessionId: string, route: SessionOwnerRoute): Promise<boolean | undefined> {
  return Promise.race([
    getSession(sessionId, route).then(
      () => true,
      (error: unknown) =>
        /\b404\b.*(session not found|profile '[^']*' does not exist)/is.test(String(error)) ? false : undefined
    ),
    new Promise<undefined>(resolve => setTimeout(() => resolve(undefined), ANSWER_TIMEOUT_MS))
  ])
}

/**
 * Where an `@session:` link opens. The link names no machine, and two machines can hold the same id, so it opens
 * only when it is certain which chat is meant. `source` is the owner of the agent that wrote the link: its own
 * machine comes first. A link a person wrote has none: receiving it says nothing about where the chat is. Then
 * exactly one machine must have the chat, and every machine must have answered. Undefined leaves a single machine
 * to the normal resolution. Null: not certain, so nothing may open.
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
  const listed = listedOwners(sessionId, profile)

  if (source) {
    const agent = profile || source.profile

    const here = listed.find(
      route =>
        route.connectionId === source.connectionId &&
        normalizeProfileKey(route.targetProfile || route.profile) === normalizeProfileKey(agent)
    )

    const route = here ?? { connectionId: source.connectionId, profile: agent }
    const answer = here ? true : await hasChat(sessionId, route)

    if (answer !== false) {
      return answer ? open(route) : null
    }
  }

  const unlisted = machines
    .filter(entry => entry.id !== source?.connectionId && !listed.some(route => route.connectionId === entry.id))
    .map(entry => ({ connectionId: entry.id, profile: profile || 'default' }))

  const answers = await Promise.all(unlisted.map(route => hasChat(sessionId, route)))
  const owners = [...listed, ...unlisted.filter((_, index) => answers[index])]

  return owners.length === 1 && !answers.includes(undefined) ? open(owners[0]) : null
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
