import { $activeGatewayProfile } from '@/store/profile'
import { $connection } from '@/store/session'
import { unresolvedSessionOwnerError } from '@/store/session-owner-resolution'
import {
  requestForSessionProfile,
  type SessionOwnerScope,
  sessionRpcNeedsProfileRoute
} from '@/store/session-request-router'
import { knownOwnerForSession } from '@/store/session-states'

import type { GatewayRequest } from './utils'

const capturedRequests = new WeakMap<GatewayRequest, SubmissionDestination>()

export interface SubmissionDestination {
  readonly scopeKey: string
  readonly owner: SessionOwnerScope
  readonly requestGateway: GatewayRequest
  /** The ambient connection authority captured when the submission started. */
  readonly connectionAuthority: string | null
  /** The ambient connection mode captured when the submission started. */
  readonly connectionMode?: 'local' | 'remote'
  /** The backend the send goes out on: the owner's route, else the ambient
   *  connection captured with it. */
  readonly source: { readonly connectionId: string; readonly profile: string }
}

// Window visibility, logs and registry discovery replace this descriptor.
// Only transport/auth authority may invalidate an in-flight write.
export function connectionAuthorityKey(connection = $connection.get()): string | null {
  return (
    connection &&
    JSON.stringify([
      connection.baseUrl,
      connection.wsUrl,
      connection.token,
      connection.connectionId,
      connection.mode,
      connection.profile,
      connection.authMode
    ])
  )
}

/** Capture a submission's routing decision up front. A known owner pins its own
 *  socket. A session whose owner is UNKNOWN is REFUSED here instead of riding
 *  the ambient gateway: "active" is presentation state with no routing
 *  authority, and an ambient send names no connection — after an SSH/remote
 *  socket was evicted, dropped, or re-homed (store/gateway's
 *  restoreActiveToPrimaryIfEvicted) the ambient route IS this machine's pool, so
 *  the prompt executed on the LOCAL host while its chat lived on the remote one
 *  (HADESK-1362). The refusal rejects the send inside the composer's own error
 *  path, so it reaches the user as a failed send with a Retry, never as a turn
 *  on another machine.
 *
 *  A fresh draft (no session yet) is the one legitimate ambient case: there is
 *  nothing to misroute, and the create it performs publishes the chat's exact
 *  owner — which `destinationAfterCreate` then pins. */
export function captureSubmissionDestination(
  sessionId: string | null | undefined,
  request: GatewayRequest,
  restoredOwner?: { owner: SessionOwnerScope }
): SubmissionDestination {
  const captured = capturedRequests.get(request)

  if (captured && !restoredOwner) {
    return captured
  }

  const knownOwner = restoredOwner ? restoredOwner.owner : knownOwnerForSession(sessionId)
  const owner = knownOwner && typeof knownOwner === 'object' ? Object.freeze({ ...knownOwner }) : knownOwner

  // Only the entry rung refuses: a `restoredOwner` caller re-captures the route a
  // create just published, and must keep that create's destination when the
  // owner did not publish (the new session demonstrably lives on the socket that
  // minted it).
  const refusal = restoredOwner ? null : unresolvedSessionOwnerError(owner, { method: 'prompt.submit', sessionId })

  const connectionAuthority = connectionAuthorityKey()
  const profile = $activeGatewayProfile.get()

  const guardedRequest: GatewayRequest = (method, params, timeoutMs) => {
    if (connectionAuthority !== connectionAuthorityKey() || profile !== $activeGatewayProfile.get()) {
      return Promise.reject(new Error('Submission destination changed; retry from the original session'))
    }

    return timeoutMs === undefined ? request(method, params) : request(method, params, timeoutMs)
  }

  const connection = $connection.get()

  const scopeKey = JSON.stringify(
    owner && typeof owner === 'object'
      ? [owner.connectionId, owner.profile]
      : [connection?.connectionId ?? connection?.baseUrl ?? null, profile]
  )

  const source = Object.freeze(
    owner && typeof owner === 'object'
      ? { connectionId: owner.connectionId, profile: owner.profile }
      : { connectionId: connection?.connectionId ?? '', profile }
  )

  const destination = Object.freeze({
    scopeKey,
    owner,
    source,
    connectionAuthority,
    connectionMode: connection?.mode,
    requestGateway: <T>(method: string, params?: Record<string, unknown>, timeoutMs?: number) => {
      if (refusal) {
        return Promise.reject(refusal)
      }

      return typeof owner === 'object' && owner !== null
        ? requestForSessionProfile<T>(owner, guardedRequest, method, params, timeoutMs)
        : guardedRequest<T>(method, params, timeoutMs)
    }
  })

  capturedRequests.set(destination.requestGateway, destination)

  return destination
}

/** A fresh draft had no owner at entry, so it held the ambient socket. The
 * create it performed published the chat's exact owner; a profile activation
 * settling during that create moves the ambient authority, not this session.
 * Without a published owner the entry guard still decides. */
export function destinationAfterCreate(
  destination: SubmissionDestination,
  sessionId: string,
  request: GatewayRequest
): SubmissionDestination {
  const owner = destination.owner ? undefined : knownOwnerForSession(sessionId)

  return sessionRpcNeedsProfileRoute(owner) ? captureSubmissionDestination(sessionId, request, { owner }) : destination
}

/** A draft created outside this submit (slash kickoff) had no owner at entry.
 * Journal its published route only if it is the SAME captured authority. */
export function sameAuthorityPublishedOwner(
  destination: SubmissionDestination,
  sessionId: null | string | undefined,
  request: GatewayRequest
): SessionOwnerScope {
  const published = captureSubmissionDestination(sessionId, request, { owner: knownOwnerForSession(sessionId) })

  return published.scopeKey === destination.scopeKey ? published.owner : undefined
}
