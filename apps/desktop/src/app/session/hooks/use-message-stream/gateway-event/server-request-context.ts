import { JSON_RPC_INTERNAL_ERROR } from '@hermes/shared'

import type { ScopedServerRequest } from '@/store/gateway'
import { $sessions, sessionMatchesStoredId } from '@/store/session'

import type { GatewayEventDeps } from './types'

// What the server-request handler modules share: a handler's context and the guards of the
// blocking-input family. `server-requests.ts` owns the method registry and the dispatch.

export const str = (v: unknown): string => (typeof v === 'string' ? v : '')

export const num = (v: unknown): number | undefined => (typeof v === 'number' ? v : undefined)

/** Answer a string-valued request with a JSON-encoded result ('' = nothing / unavailable). */
export const answerValue = (request: ScopedServerRequest, result: unknown) =>
  request.respond({ value: result ? JSON.stringify(result) : '' })

/**
 * Whether a request's `session_id` names the same conversation as the pane's
 * active session. The two sides are not always the same identity class: the
 * gateway stamps requests with the RUNTIME session id — which auto-compression
 * rotates mid-conversation — while the pane may hold the durable/lineage id it
 * navigated to, so plain equality refuses the very session on screen (#122062).
 * Compare through the stored id each side resolves to (an unknown id passes
 * through unchanged: it may already be a stored id), then through the lineage,
 * so a compression-rotated tip and its root still read as one conversation.
 * The lineage leg requires ONE session row to answer to both ids — branch
 * siblings share a root but are distinct conversations.
 */
export function requestNamesActiveSession({
  activeSessionId,
  sessionId,
  storedIdForRuntimeId = () => undefined
}: {
  activeSessionId: null | string
  sessionId: string
  storedIdForRuntimeId?: (runtimeId: string) => string | undefined
}): boolean {
  if (!sessionId || !activeSessionId) {
    return false
  }

  if (sessionId === activeSessionId) {
    return true
  }

  const requestStoredId = storedIdForRuntimeId(sessionId) ?? sessionId
  const activeStoredId = storedIdForRuntimeId(activeSessionId) ?? activeSessionId

  if (requestStoredId === activeStoredId) {
    return true
  }

  return $sessions
    .get()
    .some(
      session => sessionMatchesStoredId(session, requestStoredId) && sessionMatchesStoredId(session, activeStoredId)
    )
}

export interface ServerRequestContext {
  deps: Pick<
    GatewayEventDeps,
    'activeSessionIdRef' | 'sessionInterrupted' | 'sessionStateByRuntimeIdRef' | 'updateSessionState' | 'upsertToolCall'
  >
  request: ScopedServerRequest
  /** The session the request names ('' when unscoped). */
  sessionId: string
  /** The named session is the one on screen. */
  isActiveSession: boolean
}

export type Handler = (ctx: ServerRequestContext) => void

export const markNeedsInput = (ctx: ServerRequestContext) => {
  if (ctx.sessionId) {
    ctx.deps.updateSessionState(ctx.sessionId, state => ({ ...state, needsInput: true }))
  }
}

/**
 * A blocking-input card must not park for a session whose runtime is already
 * interrupted — the user hit Stop, or `removeSession` marked the doomed runtime
 * interrupted before it deletes the row. A frame still in flight would otherwise
 * re-create an overlay (and native notification) for a turn that is gone
 * (#75587). Answer it rather than drop it: the backend blocks on this frame, and
 * an error reply is the same "unanswered" its own `request.cancel` produces, so
 * the tool returns now instead of waiting out its deadline. Sessionless requests
 * (app-level Bot Screen install) are never gated.
 */
export const declineIfSessionStopped = (ctx: ServerRequestContext): boolean => {
  if (!ctx.sessionId || !ctx.deps.sessionInterrupted(ctx.sessionId)) {
    return false
  }

  ctx.request.fail(JSON_RPC_INTERNAL_ERROR, 'session interrupted')

  return true
}
