// Per-method rules for the gateway wire: which calls need an attached socket, and which params a legacy peer refuses.

import { jsonRpcErrorReason, JsonRpcGatewayError } from '@hermes/shared'

/** The gateway refused the request's shape before running it: 4000 on the legacy door, `invalid_params` on the owner's. */
export const refusesParams = (error: unknown): boolean =>
  (error instanceof JsonRpcGatewayError && error.code === 4000) || jsonRpcErrorReason(error) === 'invalid_params'

// Methods the owner admits only on a socket subscribed to the session (it refuses the rest with
// permission_denied): resume the session on THIS socket first. The attach verbs, /btw, /bg and
// preview.restart gate on the same subscription as prompt.submit (gateway/session_ancillary.py,
// session_images.py, session_tui_side.py).
export const ATTACH_REQUIRED = new Set([
  'prompt.submit',
  'approval.respond',
  'clarify.respond',
  'clarify.lock',
  'clarify.activity',
  'session.interrupt',
  'session.redirect',
  'session.steer',
  'prompt.cancel',
  'session.rewind',
  'prompt.steer_queued',
  'prompt.replace_queued',
  'prompt.send_queued_next',
  'prompt.resume_queue',
  'file.attach',
  'image.attach_bytes',
  'prompt.btw',
  'prompt.background',
  'preview.restart'
])

// A branch is a CAS mutation on the PARENT: an un-attached parent (right-click on a sidebar row
// that was never opened) has no cached revision, so attach it first to learn one. Move to project
// (`session_key`) is the same CAS mutation on a sidebar row.
export const PARENT_ATTACH_REQUIRED = new Set([
  'session.branch',
  'session.branch_stored',
  'session.branch_whole',
  'session.workspace.move'
])

// About the socket or the whole machine, never one agent: sent as the caller wrote them.
const UNSCOPED = new Set(['gateway.capabilities', 'machine.facts', 'ping', 'runtime.describe'])

/** Whether a request naming no chat may name the agent its socket was dialed for. */
export const mayNameDialedProfile = (method: string): boolean => !method.startsWith('client.') && !UNSCOPED.has(method)

// Canonical-only keys. The legacy `hermes serve` contract refuses an unknown key as version skew
// (4000), so they are stripped on a non-canonical dial. `prompt.submit` keeps its `submission_id`
// on purpose: the submit path retries identityless on that exact refusal and records the send as
// legacy-attempted, which a silent strip here would hide. `attachments` is stripped on legacy
// `prompt.submit`: legacy `image.attach_bytes` queues images onto the session directly, while
// legacy `PromptSubmitParams` rejects `attachments` with 4000. A message-level `session.branch`
// keeps its legacy `count` prefix; only the canonical row boundary is dropped.
const LEGACY_STRIP: Record<string, string[]> = {
  'session.create': ['request_id'],
  'session.branch_stored': ['request_id'],
  'session.branch': ['through_message_id'],
  'prompt.submit': ['attachments'],
  // A Stop's queue hold and execution fence are canonical-only params; a legacy peer rejects them.
  'session.interrupt': ['hold_queue', 'execution_generation']
}

export function legacyParams(method: string, params: Record<string, unknown>): Record<string, unknown> {
  const strip = LEGACY_STRIP[method]

  if (!strip || !strip.some(key => key in params)) {
    return params
  }

  return Object.fromEntries(Object.entries(params).filter(([key]) => !strip.includes(key)))
}

// Only a first page has an unpaged equivalent. Never turn a cursor request into a repeat of page one.
export function isFirstProjectPage(method: string, params: Record<string, unknown>): boolean {
  return (
    (method === 'projects.tree' && 'per_project_limit' in params) ||
    (method === 'projects.project_sessions' && 'limit' in params && !('cursor' in params))
  )
}

export function projectPageParams(
  method: string,
  params: Record<string, unknown>,
  paging: boolean
): Record<string, unknown> {
  if (paging) {
    return params
  }

  const { per_project_limit: _perProject, limit: _limit, pinned_ids: _pinned, ...rest } = params

  return method === 'projects.tree' ? { ...rest, preview_limit: 3 } : rest
}
