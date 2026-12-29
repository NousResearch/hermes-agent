import { $activeGatewayProfile } from '@/store/profile'
import { $connection } from '@/store/session'
import {
  ambientGatewayOwnsEverySession,
  sessionOwnerIsKnown,
  unresolvedSessionOwnerError
} from '@/store/session-owner-resolution'
import {
  requestForSessionProfile,
  type SessionOwnerScope,
  sessionRpcNeedsProfileRoute
} from '@/store/session-request-router'
import { knownOwnerForSession, runtimeSessionOwner, storedSessionIdForRuntimeId } from '@/store/session-states'

import { resolveSessionOwner } from '../use-session-actions/utils'

import type { GatewayRequest } from './utils'

const capturedRequests = new WeakMap<GatewayRequest, SubmissionDestination>()

export interface SubmissionDestination {
  /** The durable session this submission addresses, when it has one. */
  readonly sessionId: string | null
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
  /** Resolve the session's owner before a side channel that cannot infer it
   *  from a routed request (an HTTP upload, a host file read). Throws the same
   *  refusal the RPC gate would when the owner stays unknown and the ambient
   *  backend is not provably the only one — never silently returns a local
   *  fallback. Returns the captured (or freshly resolved) owner. */
  readonly assertResolved: (method: string, runtimeId?: null | string) => Promise<SessionOwnerScope>
}

interface CaptureOptions {
  /** True when `request` is the window's AMBIENT dispatcher (the submit path).
   *  Only then may this capture probe/fail closed: a caller-supplied routed
   *  gateway already names its owner and is trusted as-is. */
  readonly ambient?: boolean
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
 *  socket. When the caller handed us the window's AMBIENT dispatcher and the
 *  owner is UNKNOWN, every RPC re-resolves the owner at CALL time (a create,
 *  resume, or event may publish it meanwhile); only after the async owner ladder
 *  misses does the request fail closed instead of riding the ambient gateway.
 *  "Active" is presentation state with no routing authority, and an ambient send
 *  names no connection — after an SSH/remote socket was evicted, dropped, or
 *  re-homed (store/gateway's restoreActiveToPrimaryIfEvicted) the ambient route
 *  IS this machine's pool, so the prompt executed on the LOCAL host while its
 *  chat lived on the remote one (HADESK-1362). The refusal rejects the send
 *  inside the composer's own error path, so it reaches the user as a failed send
 *  with a Retry, never as a turn on another machine.
 *
 *  A caller-supplied routed gateway (`ambient` unset) is never gated here: it
 *  already names the backend it targets (a tile, an edit composer, a browser
 *  staged upload).
 *
 *  A fresh draft (no session yet) is the one legitimate ambient case: there is
 *  nothing to misroute, and the create it performs publishes the chat's exact
 *  owner — which `destinationAfterCreate` then pins. */
export function captureSubmissionDestination(
  sessionId: string | null | undefined,
  request: GatewayRequest,
  restoredOwner?: { owner: SessionOwnerScope },
  options: CaptureOptions = {}
): SubmissionDestination {
  const captured = capturedRequests.get(request)

  if (captured && !restoredOwner) {
    return captured
  }

  const knownOwner = restoredOwner ? restoredOwner.owner : knownOwnerForSession(sessionId)
  const owner = knownOwner && typeof knownOwner === 'object' ? Object.freeze({ ...knownOwner }) : knownOwner
  const ambient = Boolean(options.ambient)
  const routingSessionId = sessionId ?? null

  // The owner the request path actually uses. A route captured up front is
  // authoritative; an unresolved one is refreshed from the live owner ladder.
  let pinnedOwner = sessionOwnerIsKnown(owner) ? owner : undefined

  // Re-read the synchronous owner ladder on every call: a create, resume, or
  // event may have published the exact route since capture. This must stay
  // synchronous for a known (or sole-backend) owner so an ordinary send still
  // reaches the wire in the Enter task.
  const currentOwner = (runtimeId?: unknown): SessionOwnerScope => {
    if (sessionOwnerIsKnown(pinnedOwner)) {
      return pinnedOwner
    }

    // Match the dispatcher: an event can name only the bound runtime, not its
    // stored id. Never borrow an owner from a runtime that is not this session.
    const hinted =
      knownOwnerForSession(routingSessionId) ??
      (routingSessionId && typeof runtimeId === 'string' && storedSessionIdForRuntimeId(runtimeId) === routingSessionId
        ? runtimeSessionOwner(runtimeId)
        : undefined)

    if (sessionOwnerIsKnown(hinted)) {
      pinnedOwner = hinted
    }

    return pinnedOwner
  }

  const probeOwner = async (runtimeId?: null | string): Promise<SessionOwnerScope> => {
    const current = currentOwner(runtimeId)

    if (sessionOwnerIsKnown(current) || !routingSessionId || ambientGatewayOwnsEverySession()) {
      return current
    }

    const resolved = await resolveSessionOwner(routingSessionId)

    if (sessionOwnerIsKnown(resolved)) {
      pinnedOwner = resolved
    }

    return pinnedOwner
  }

  const connectionAuthority = connectionAuthorityKey()
  const profile = $activeGatewayProfile.get()

  const authorityChanged = () =>
    connectionAuthority !== connectionAuthorityKey() || profile !== $activeGatewayProfile.get()

  const guardedRequest: GatewayRequest = (method, params, timeoutMs) => {
    if (authorityChanged()) {
      return Promise.reject(new Error('Submission destination changed; retry from the original session'))
    }

    return timeoutMs === undefined ? request(method, params) : request(method, params, timeoutMs)
  }

  // Resolve the owner, or throw the same refusal the RPC gate would. Shared by
  // the lazy RPC path and the side channels that cannot read an RPC target.
  const assertOwner = async (method: string, runtimeId?: null | string): Promise<SessionOwnerScope> => {
    const resolved = await probeOwner(runtimeId)
    const refusal = unresolvedSessionOwnerError(resolved, { method, sessionId: routingSessionId })

    if (refusal) {
      throw refusal
    }

    // A profile alone cannot authorize rebinding to the window after a lookup:
    // if the authority or profile drifted while it was in flight, a side
    // channel (image upload, host read) would follow the NEW machine. Refuse.
    if (typeof resolved === 'string' && authorityChanged()) {
      throw new Error('Submission destination changed; retry from the original session')
    }

    return resolved
  }

  // An exact route pins its own socket. A bare profile — or no owner — keeps
  // the ambient dispatcher's own profile routing (its callers' contract).
  const dispatch = <T>(
    resolvedOwner: SubmissionDestination['owner'],
    method: string,
    params?: Record<string, unknown>,
    timeoutMs?: number
  ): Promise<T> =>
    typeof resolvedOwner === 'object' && resolvedOwner !== null
      ? requestForSessionProfile<T>(resolvedOwner, guardedRequest, method, params, timeoutMs)
      : guardedRequest<T>(method, params, timeoutMs)

  // An AMBIENT request re-resolves lazily per method. A routed caller gateway is
  // used as it is (or pinned to the owner captured with it); resolution here
  // would substitute our routing for the caller's.
  const requestGateway: GatewayRequest = (method, params, timeoutMs) => {
    if (!ambient) {
      return dispatch(owner, method, params, timeoutMs)
    }

    // Session-less calls (wake.status, models, …) can never be routed by a
    // chat owner and must not be refused as if they were. Match the dispatcher:
    // only a real session_id makes the call session-scoped.
    const sessionParams = params?.session_id
    const sessionScoped = typeof sessionParams === 'string' && sessionParams.length > 0
    // A single-profile install has no cross-profile topology: its ambient
    // gateway owns every session, so it needs no async probe.
    const known = sessionScoped ? currentOwner(sessionParams) : currentOwner()

    if (!sessionScoped || sessionOwnerIsKnown(known) || !routingSessionId || ambientGatewayOwnsEverySession()) {
      return dispatch(known, method, params, timeoutMs)
    }

    return assertOwner(method).then(resolved => dispatch(resolved, method, params, timeoutMs))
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

  const destination: SubmissionDestination = Object.freeze({
    sessionId: routingSessionId,
    scopeKey,
    owner,
    source,
    connectionAuthority,
    connectionMode: connection?.mode,
    requestGateway,
    assertResolved: assertOwner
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

  // A resume can publish a profile without identifying a new connection.
  // Preserve the entry source and its drift guard until an exact route exists;
  // a fresh draft (different session) still adopts what its create published.
  if (destination.sessionId === sessionId && typeof owner === 'string') {
    return destination
  }

  return sessionRpcNeedsProfileRoute(owner)
    ? captureSubmissionDestination(sessionId, request, { owner }, { ambient: true })
    : destination
}

/** A draft created outside this submit (slash kickoff) had no owner at entry.
 * Journal its published route only if it is the SAME captured authority. */
export function sameAuthorityPublishedOwner(
  destination: SubmissionDestination,
  sessionId: null | string | undefined,
  request: GatewayRequest
): SessionOwnerScope {
  const published = captureSubmissionDestination(sessionId, request, {
    owner: knownOwnerForSession(sessionId)
  })

  return published.scopeKey === destination.scopeKey ? published.owner : undefined
}
