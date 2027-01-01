import { isMissingRestEndpoint } from '@/lib/gateway-rpc'
import { gatewayReauthAsError } from '@/lib/with-timeout'
import type { SessionInfo } from '@/types/hermes'

import { getApiRequestConnection, hermesApi } from './client'
import { withBooleanFlags } from './session-flags'

/** `POST /api/profiles/sessions/locate`: which agents hold each chat. */
export interface LocatedSessions {
  /** The agents whose store was read. */
  agents: string[]
  /** The agents that gave no answer; while there is one, `missing` is empty. */
  errors: { error: string; profile: string }[]
  found: Record<string, string[]>
  missing: string[]
  /** On request, each found chat as every holder's by-id read answers it: chat id, then agent. */
  rows?: Record<string, Record<string, SessionInfo>>
}

/** What the gateway accepts in one request. */
export const LOCATE_MAX_IDS = 200
export const LOCATE_MAX_ID_LENGTH = 200

const LOCATE_TIMEOUT_MS = 30_000

// The machines whose agent list said they answer this. Never tried on another: an older gateway
// would get one request more than before, on every pass.
const locatesSessions = new Set<string>()

/** The machine a request goes to: the one it names, else the one in front. */
export const machine = (connectionId?: null | string): string => connectionId || getApiRequestConnection() || 'local'

/** What `GET /api/profiles` said, for the machine that request goes to (read when it is sent). */
export function locateSupportFor(connectionId?: null | string): (supported: boolean) => void {
  const asked = machine(connectionId)

  return supported => void (supported ? locatesSessions.add(asked) : locatesSessions.delete(asked))
}

export const canLocateSessions = (): boolean => locatesSessions.has(machine())

export function forgetLocateSupport(): void {
  locatesSessions.clear()
}

/** The gateway's own 404 or 405, as JSON. A proxy's page says nothing about the route. */
const saysNoRoute = (error: unknown): boolean => {
  const message = error instanceof Error ? error.message : ''

  return /^\s*40[45]:\s*\{/.test(message) && (isMissingRestEndpoint(error) || /method not allowed/i.test(message))
}

/** Null when the gateway turns out not to have the route (it was replaced by an older one). */
export async function locateSessions(ids: readonly string[], rows = false): Promise<LocatedSessions | null> {
  const noteSupport = locateSupportFor()
  const from = machine()

  try {
    const answer = await hermesApi<LocatedSessions>({
      body: { ids, rows },
      method: 'POST',
      path: '/api/profiles/sessions/locate',
      timeoutMs: LOCATE_TIMEOUT_MS
    })

    for (const held of Object.values(answer.rows ?? {})) {
      for (const [agent, row] of Object.entries(held)) {
        // Named as the browser bridge names a by-id read's row, or opening the chat asks the serving machine.
        held[agent] = { ...withBooleanFlags(row), connection_id: from }
      }
    }

    return answer
  } catch (error) {
    if (!saysNoRoute(error)) {
      throw gatewayReauthAsError(error)
    }

    noteSupport(false)

    return null
  }
}
