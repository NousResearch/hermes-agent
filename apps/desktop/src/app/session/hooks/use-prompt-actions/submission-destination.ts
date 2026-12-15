import { $activeGatewayProfile } from '@/store/profile'
import { $connection } from '@/store/session'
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
    requestGateway: <T>(method: string, params?: Record<string, unknown>, timeoutMs?: number) =>
      typeof owner === 'object' && owner !== null
        ? requestForSessionProfile<T>(owner, guardedRequest, method, params, timeoutMs)
        : guardedRequest<T>(method, params, timeoutMs)
  })

  capturedRequests.set(destination.requestGateway, destination)

  return destination
}

/** Who a send belongs to, taken where the user acted (the composer), before
 *  anything asynchronous (composer middleware) runs. The dispatcher compares it
 *  to the owner it sees on arrival and refuses the send when they differ. */
export interface SubmissionOwnerBinding {
  readonly connectionAuthority: string | null
  readonly owner: SessionOwnerScope
  readonly profile: string
  readonly sessionId: string | null
  readonly storedSessionId: string | null
}

export function bindSubmissionOwner(
  sessionId: null | string | undefined,
  storedSessionId: null | string | undefined
): SubmissionOwnerBinding {
  return Object.freeze({
    connectionAuthority: connectionAuthorityKey(),
    owner: knownOwnerForSession(storedSessionId ?? sessionId),
    profile: $activeGatewayProfile.get(),
    sessionId: sessionId ?? null,
    storedSessionId: storedSessionId ?? null
  })
}

/** The bound chat now resolves to another owner. A routed owner is pinned by its
 *  route; an unrouted one rides the ambient socket, so that must not have moved. */
export function submissionOwnerMoved(binding: SubmissionOwnerBinding): boolean {
  const now = bindSubmissionOwner(binding.sessionId, binding.storedSessionId)

  if (JSON.stringify(now.owner ?? null) !== JSON.stringify(binding.owner ?? null)) {
    return true
  }

  return (
    !(typeof binding.owner === 'object' && binding.owner !== null) &&
    (now.connectionAuthority !== binding.connectionAuthority || now.profile !== binding.profile)
  )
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
