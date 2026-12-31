import { probeStoredSession } from '@/app/session/hooks/use-session-actions/utils'
import type { TranscriptOwner } from '@/components/assistant-ui/transcript-owner-context'
import { translateNow } from '@/i18n'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { $primaryGatewayRoute } from '@/store/gateway-primary-route'
import { notify } from '@/store/notifications'
import { normalizeProfileKey } from '@/store/profile'
import { ownerLookupSessionRows, sessionMatchesStoredId } from '@/store/session'
import { isSessionOwnerRoute, type SessionOwnerRoute } from '@/store/session-request-router'
import { knownOwnerForSession } from '@/store/session-states'

import { openSession, type OpenSessionWorkspaceScope } from './open-session'

/** Longest wait for the link's own machine to say whether it has the chat, and for the others. */
const SOURCE_TIMEOUT_MS = 8_000
const OTHERS_TIMEOUT_MS = 3_000

type Probe = Awaited<ReturnType<typeof probeStoredSession>>['status']

const sameAgent = (a: string, b: string) => normalizeProfileKey(a) === normalizeProfileKey(b)

/** The machines the app already knows to hold `sessionId`, one route each. A row or an agent without a
 *  machine is the primary's. */
function knownHolders(sessionId: string, profile?: string): SessionOwnerRoute[] {
  const primary = $primaryGatewayRoute.get().connectionId
  const owner = knownOwnerForSession(sessionId)

  const routes: SessionOwnerRoute[] = [
    ...(isSessionOwnerRoute(owner) ? [owner] : []),
    ...ownerLookupSessionRows()
      .filter(row => sessionMatchesStoredId(row, sessionId))
      .map(row => ({ connectionId: row.connection_id?.trim() || primary || '', profile: row.profile?.trim() || 'default' }))
  ]

  const holders = new Map<string, SessionOwnerRoute>()

  for (const { connectionId, ...route } of routes) {
    const named = !profile || [route.profile, route.targetProfile].some(name => name && sameAgent(name, profile))

    if (connectionId && named && !holders.has(connectionId)) {
      holders.set(connectionId, { ...route, connectionId })
    }
  }

  return [...holders.values()]
}

function probe(sessionId: string, route: SessionOwnerRoute, timeoutMs: number): Promise<Probe> {
  return Promise.race([
    probeStoredSession(sessionId, route).then(
      result => result.status,
      (): Probe => 'inconclusive'
    ),
    new Promise<Probe>(resolve => setTimeout(() => resolve('inconclusive'), timeoutMs))
  ])
}

/**
 * Where an `@session:` link opens. The link names no machine, and two machines can hold the same id. The
 * machine of the chat it stands in (`source`) comes first, since the agent that wrote it works there; else the
 * only other machine that has the chat. Undefined leaves the owner to the normal resolution. Null: which chat
 * is meant is not certain, so none may open.
 */
export async function sessionRefScope(
  sessionId: string,
  source: null | TranscriptOwner | undefined,
  profile?: string
): Promise<null | OpenSessionWorkspaceScope | undefined> {
  const machines = ($connectionsRegistry.get()?.connections ?? []).filter(entry => !entry.agentToolsOnly)

  if (machines.length < 2) {
    return undefined
  }

  const open = (ownerRoute: SessionOwnerRoute): OpenSessionWorkspaceScope => ({ ownerRoute, workspaceMode: 'sessions' })
  const holders = knownHolders(sessionId, profile)

  if (source) {
    const here = holders.find(route => route.connectionId === source.connectionId)

    if (here) {
      return open(here)
    }

    const route = { connectionId: source.connectionId, profile: profile || source.profile }
    const status = await probe(sessionId, route, SOURCE_TIMEOUT_MS)

    // While that machine does not answer, a copy elsewhere may be another chat.
    if (status !== 'gone') {
      return status === 'found' ? open(route) : null
    }
  }

  const others = machines
    .filter(entry => entry.id !== source?.connectionId && !holders.some(route => route.connectionId === entry.id))
    .map(entry => ({ connectionId: entry.id, profile: profile || 'default' }))

  const answers = await Promise.all(others.map(route => probe(sessionId, route, OTHERS_TIMEOUT_MS)))

  holders.push(...others.filter((_, index) => answers[index] === 'found'))

  return holders.length === 1 ? open(holders[0]) : holders.length ? null : undefined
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
  } else {
    // The `tab` intent routes nothing; the visit entry uses the registered live router.
    openSession(sessionId, () => undefined, 'tab', ...(scope ? [scope] : []))
  }
}
