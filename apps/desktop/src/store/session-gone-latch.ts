import { JsonRpcGatewayError } from '@hermes/shared'

/** Session ids the gateway has told us are gone. A session-scoped RPC against a
 *  runtime the gateway no longer holds fails 4001 "session not found" — terminal
 *  for THIS runtime id, not a transient socket loss.
 *
 *  Shared by every background poller (process.list, approval.pending, goal
 *  status) and by the owner-routed RPC seam that clears it. This module is a
 *  dependency-free leaf on purpose: `session-request-router` (which every
 *  store imports) must be able to clear the latch after a successful rebind
 *  without pulling the session/tile stores into its import graph. Stores that
 *  also need the heal levers import through `runtime-gone.ts` (which re-exports
 *  this module); cycle-sensitive callers (the router, the gateway event loop)
 *  import the leaf directly. */
const goneSessions = new Set<string>()

/** Gateway JSON-RPC code for "session not found" (tui_gateway `_sess_nowait`). */
const GATEWAY_SESSION_NOT_FOUND_CODE = 4001

/** Consecutive heals per stored session id (see `runtime-gone.ts`
 *  `markRuntimeGone`). Lives here so the rebind seam below can refund it
 *  without importing the heal module. */
export const healsByStoredId = new Map<string, number>()

export interface SessionRebindInfo {
  recovered: readonly string[]
  startedAt: number
}

const rebindListeners = new Set<(ids: readonly string[], info: SessionRebindInfo) => void>()

let sessionEventClock = 0

/** Monotonic logical clock shared between session rebind dispatch and
 *  background process refreshes so a seed sent after `session.activate` /
 *  `session.resume` started can be distinguished from a later rebind without
 *  wall-clock timers. */
export function nextSessionClock(): number {
  return ++sessionEventClock
}

/** Successful rebinds per session id. A poll issued before the latest one was
 *  answered for the binding it replaced, so its "gone" verdict is stale. */
const rebindsBySession = new Map<string, number>()

export function sessionRebindCount(sid: string): number {
  return rebindsBySession.get(sid) ?? 0
}

/** Subscribe to successful `session.resume` / `session.activate` rebinds.
 *  Canonical gateways keep the same session id across reconnects and resumes,
 *  so hooks keyed only on `sessionId` never re-run unless notified here. */
export function onSessionRebound(listener: (ids: readonly string[], info: SessionRebindInfo) => void): () => void {
  rebindListeners.add(listener)

  return () => {
    rebindListeners.delete(listener)
  }
}

/** A structured refusal's `data.reason` when it is a string. Read off any object,
 *  not only a `JsonRpcGatewayError`: a frame bridged over IPC arrives as a plain
 *  object with the same fields. */
export function sessionRefusalReason(error: unknown): string | undefined {
  if (!error || typeof error !== 'object' || !('data' in error)) {
    return undefined
  }

  const data = error.data

  if (!data || typeof data !== 'object' || !('reason' in data)) {
    return undefined
  }

  return typeof data.reason === 'string' ? data.reason : undefined
}

/** Refusal reasons terminal for a session binding. `not_found` is the runtime no
 *  longer holding the id; `receipt_missing` is an absent local receipt (a purged
 *  session), which no retry can restore — unlike the transient
 *  `storage_unavailable` the wire asks clients to retry (#176757). Kept apart
 *  from the foreground `not_found`-only verdict below so a background poll stops
 *  without widening what every by-id action treats as gone. */
const GONE_REFUSAL_REASONS: Record<string, true> = { not_found: true, receipt_missing: true }

/** The verdict a structured refusal's `data.reason` gives, or undefined when the
 *  error carries no string reason. The reason is authoritative over code and
 *  message: 4001 is shared by every authority refusal, and only `not_found`
 *  means the session is gone (`permission_denied`, `session_busy`, ... do not). */
function notFoundRefusalVerdict(error: unknown): boolean | undefined {
  const reason = sessionRefusalReason(error)

  return reason === undefined ? undefined : reason === 'not_found'
}

/** Whether a foreground request (prompt recovery, by-id REST probes) failed
 *  because the session does not exist. A structured refusal decides by its
 *  reason; anything else falls back to the legacy "session not found" text,
 *  which the REST 404 body and IPC-wrapped rethrows both carry. Looser than
 *  `isSessionGoneForBackgroundPolling` on text (callers here act on one
 *  request's failure, not latch a runtime off) and stricter on code: a bare
 *  4001 without a reason is any validation refusal, not proof of absence. */
export function isSessionNotFoundError(error: unknown): boolean {
  return (
    notFoundRefusalVerdict(error) ?? /session not found/i.test(error instanceof Error ? error.message : String(error))
  )
}

/** A gone session is unrecoverable for THIS runtime id; a timeout or transport
 *  blip is not. Only the former may stop a poll — misclassifying a transient
 *  failure would silently freeze a healthy session.
 *
 *  Canonical authority errors share code 4001; their reason is authoritative.
 *  `not_found` and `receipt_missing` mean the binding is gone (the latter: the
 *  local receipt is absent, a purged session, so polling again can only repeat
 *  the refusal). Legacy errors without a reason retain the gateway's 4001
 *  contract. Codeless errors
 *  (the frame's structure was lost across the IPC bridge or a wrapped rethrow)
 *  are accepted only with a bare "session not found" body — a tool or report
 *  string that merely mentions the phrase must not latch a live runtime. */
export function isSessionGoneForBackgroundPolling(error: unknown): boolean {
  const reason = sessionRefusalReason(error)

  if (reason !== undefined) {
    return GONE_REFUSAL_REASONS[reason] === true
  }

  if (error instanceof JsonRpcGatewayError && typeof error.code === 'number') {
    return error.code === GATEWAY_SESSION_NOT_FOUND_CODE
  }

  const code =
    error && typeof error === 'object' && typeof (error as { code?: unknown }).code === 'number'
      ? (error as { code: number }).code
      : undefined

  if (code !== undefined) {
    return code === GATEWAY_SESSION_NOT_FOUND_CODE
  }

  const message = (error instanceof Error ? error.message : String(error ?? ''))
    .trim()
    .replace(/^Error invoking remote method '[^']+':\s*Error:\s*/i, '')
    .replace(/^Error:\s*/i, '')

  return /^(?:4001\s*[:,-]?\s*)?session not found[.!]?$/i.test(message)
}

export function isSessionGone(sid: null | string | undefined): boolean {
  return Boolean(sid && goneSessions.has(sid))
}

/** Latch `sid` off. Idempotent. */
export function latchSessionGone(sid: string): void {
  if (sid) {
    goneSessions.add(sid)
  }
}

/** Clear the gone-latch. Called with a session id when a fresh runtime binds to
 *  it (so polling resumes), or with no argument to reset everything (tests /
 *  a respawned backend that re-mints every runtime id). */
export function resetBackgroundPollingGuard(sid?: string): void {
  if (sid) {
    goneSessions.delete(sid)

    return
  }

  goneSessions.clear()
  // Same lifetime as the latch: a respawned backend re-mints every runtime
  // id, so every stored session's heal budget starts over too.
  healsByStoredId.clear()
}

/** Ids a successful `session.resume` / `session.activate` just rebound — the
 *  stored id it was asked for and the runtime id it answered with. Empty for
 *  any other method: a socket reconnect is NOT a rebind (the backend may have
 *  reaped the old runtime, and reopening a WebSocket does not make that id
 *  valid again). Only a successful resume/activate response is proof. */
function reboundSessionIds(method: string, params: Record<string, unknown>, result: unknown): string[] {
  if (method !== 'session.activate' && method !== 'session.resume') {
    return []
  }

  const ids: string[] = []

  for (const value of [params.session_id, (result as { session_id?: unknown } | null)?.session_id]) {
    if (typeof value === 'string' && value.trim()) {
      ids.push(value.trim())
    }
  }

  return ids
}

/** Un-latch the ids a successful `session.resume` / `session.activate` just
 *  rebound and refund the stored session's heal budget: a rebind is proof of
 *  life, so the NEXT reap can still be healed. Without the refund a backend
 *  that reaps a detached runtime a few times (per-request lease sockets
 *  closing between polls) exhausts the heal cap and the view is stuck on a
 *  phantom id forever (#100639: 1,230 approval.pending 4001s on one runtime
 *  id in 42 minutes, zero recovery). Called by the session request router on
 *  every routed RPC result; a no-op for every method but resume/activate. */
export function resetBackgroundPollingGuardAfterRebind(
  method: string,
  params: Record<string, unknown>,
  result: unknown,
  startedAt = 0
): void {
  const ids = reboundSessionIds(method, params, result)

  if (ids.length === 0) {
    return
  }

  const recovered: string[] = []

  for (const id of ids) {
    if (goneSessions.delete(id)) {
      recovered.push(id)
    }
    healsByStoredId.delete(id)
    rebindsBySession.set(id, sessionRebindCount(id) + 1)
  }

  const info: SessionRebindInfo = { recovered, startedAt }

  for (const listener of rebindListeners) {
    listener(ids, info)
  }
}

/** Adapt a store-level gateway handle (`$gateway.get()` or the narrower
 * `ApprovalGateway` shape) to the ambient-request callback
 * `requestForOwnedSession` expects. Callers that never pass a deadline keep the
 * 2-arg call shape exactly (gateway.request callers assert on it); one that
 * does (approval.respond, #55433) has the deadline forwarded. */
export function ambientRequestFor(gateway: {
  request: (
    method: string,
    params: Record<string, unknown>,
    timeoutMs?: number,
    signal?: AbortSignal
  ) => Promise<unknown>
}): <R>(method: string, params?: Record<string, unknown>, timeoutMs?: number, signal?: AbortSignal) => Promise<R> {
  return <R>(method: string, params?: Record<string, unknown>, timeoutMs?: number, signal?: AbortSignal) =>
    (timeoutMs === undefined && signal === undefined
      ? gateway.request(method, params ?? {})
      : gateway.request(method, params ?? {}, timeoutMs, signal)) as Promise<R>
}
