import { $activeGatewayProfile } from '@/store/profile'
import { $connection } from '@/store/session'
import {
  requestForSessionProfile,
  type SessionOwnerScope,
  sessionRpcNeedsProfileRoute
} from '@/store/session-request-router'
import { knownOwnerForSession } from '@/store/session-states'

import { forwardGatewayRequest, type GatewayRequest } from './utils'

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

/** Capture before preprocessing, not when the prepared payload finally sends.
 * Unknown legacy owners may use the existing dispatcher only while its ambient
 * connection/profile is unchanged; a write must never fall to a new socket. */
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

  const connectionAuthority = connectionAuthorityKey()
  const profile = $activeGatewayProfile.get()

  const guardedRequest: GatewayRequest = (method, params, timeoutMs, signal) => {
    if (connectionAuthority !== connectionAuthorityKey() || profile !== $activeGatewayProfile.get()) {
      return Promise.reject(new Error('Submission destination changed; retry from the original session'))
    }

    return forwardGatewayRequest(request, method, params, timeoutMs, signal)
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
    // `signal` (a confirmed send's dispatch guard) rides through routing to the wire; absent, the
    // call keeps its unguarded arity.
    requestGateway: <T>(method: string, params?: Record<string, unknown>, timeoutMs?: number, signal?: AbortSignal) =>
      typeof owner === 'object' && owner !== null
        ? signal === undefined
          ? requestForSessionProfile<T>(owner, guardedRequest, method, params, timeoutMs)
          : requestForSessionProfile<T>(owner, guardedRequest, method, params, timeoutMs, signal)
        : forwardGatewayRequest<T>(guardedRequest, method, params, timeoutMs, signal)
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
