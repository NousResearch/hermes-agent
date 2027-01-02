import { JSON_RPC_METHOD_NOT_FOUND, JsonRpcGatewayError } from '@hermes/shared'

/** True when a JSON-RPC call failed because the backend predates the method.
 *  The gateway answers -32601 (`tui_gateway/server.py::dispatch`) and the
 *  shared client keeps that code on the error; the message match is only for
 *  errors that lost their frame across the IPC bridge or a wrapped rethrow. */
export function isMissingRpcMethod(error: unknown): boolean {
  const code = error && typeof error === 'object' ? (error as { code?: unknown }).code : undefined

  if (typeof code === 'number') {
    return code === JSON_RPC_METHOD_NOT_FOUND
  }

  const message = error instanceof Error ? error.message : String(error)

  return /method not found|-32601|unknown method|no such method/i.test(message)
}

export function isOutOfSyncRpcParams(error: Error | string): boolean {
  return /out of sync \(different versions\)/i.test(error.toString())
}

/** REST twin of isMissingRpcMethod: the route does not exist on this backend.
 *  Matches the backend catch-all ('404: {"detail":"No such API endpoint: …}'),
 *  FastAPI's bare 404 on headless serve — directly, or wrapped as "Error
 *  invoking remote method 'hermes:api': Error: 404: …" through the IPC bridge
 *  — and the Electron JSON-guard ("endpoint is likely missing"). Transient
 *  failures (timeouts, 5xx, connection refused) must NOT match: they are
 *  retryable, not a capability verdict. Only sound for calls where a 404 can
 *  mean nothing else — a route with path params can 404 on a bad id. */
export function isMissingRestEndpoint(error: unknown): boolean {
  const message = error instanceof Error ? error.message : String(error)

  return (
    /no such api endpoint/i.test(message) ||
    /endpoint is likely missing/i.test(message) ||
    /(?:^\s*|error:\s*)404\b/i.test(message)
  )
}

/** Narrow twin of isMissingRestEndpoint for routes with path params: only a
 *  backend catch-all verdict (or the Electron HTML guard) proves the ROUTE is
 *  absent; a handler's own 404 (unknown session/profile) never matches. Two
 *  catch-alls exist: `hermes dashboard` answers unmatched `/api/*` with
 *  "No such API endpoint", and headless `hermes serve` (what Desktop's SSH
 *  remotes launch) answers every unmatched GET with its fixed "web UI disabled"
 *  body. A bare `{"detail":"Not Found"}` is not a route verdict. */
export function isUnroutedRestPath(error: unknown): boolean {
  const message = error instanceof Error ? error.message : String(error)

  return (
    /no such api endpoint|endpoint is likely missing/i.test(message) ||
    /(?:^\s*|error:\s*)404:.*headless backend \(hermes serve\): web ui disabled/i.test(message)
  )
}

/** isUnroutedRestPath for a POST: a backend that serves its web UI for every unmatched GET answers an
 *  unknown POST with 405, and a bare app with `{"detail":"Not Found"}`. A handler's own 404 (an unknown
 *  profile) names what is missing and never matches. */
export function isMissingPostRoute(error: unknown): boolean {
  const message = error instanceof Error ? error.message : String(error)

  return (
    isUnroutedRestPath(error) || /(?:^\s*|error:\s*)(?:405\b|404:\s*\{"detail":\s*"Not Found"\})/i.test(message)
  )
}

/** True when the backend refused a request because it owns the profile and the
 *  call is offline-only maintenance (`web_server_sessions.py::_with_session_maintenance`
 *  → HTTP 409 "Exclusive maintenance refused"). The refusal is the steady state
 *  for as long as that gateway runs, so callers treat it as terminal, not
 *  transient. Only the anchored `409: {...}` status marker — bare, or wrapped as
 *  "Error invoking remote method 'hermes:api': Error: 409: …" by the IPC bridge —
 *  counts; a `409` token inside a message body ("Query returned 409 rows", "4096")
 *  never does. */
export function isOfflineMaintenance(error: unknown): boolean {
  const message = error instanceof Error ? error.message : String(error)

  return /(?:^\s*|error:\s*)409:/i.test(message)
}

/** True when a prompt response raced a backend-side timeout / completion. */
export function isMissingPendingPromptRequest(error: unknown, key: string): boolean {
  const message = error instanceof Error ? error.message : String(error)

  return message.toLowerCase().includes(`no pending ${key.toLowerCase()} request`)
}

/** True when a pre-deferral backend refused a mid-turn model switch (4009).
 *  Current gateways park the pick and answer `scope: "pending"` instead. */
export function isBusySessionModelSwitch(error: unknown): boolean {
  if (error instanceof JsonRpcGatewayError && error.code !== undefined && error.code !== 4009) {
    return false
  }

  const message = error instanceof Error ? error.message : String(error)

  return /^session busy\b.*\bbefore switching models\b/i.test(message)
}

interface GatewayRefusalData {
  detail?: unknown
  field?: unknown
  platform?: unknown
  reason?: unknown
}

const REFUSED_CONTROL_CODES = new Set(['permission_denied', 'unsupported_command'])

/** Why the gateway refused to control a chat. `platform`: the messaging app the chat belongs to, or null when
 *  the gateway named none (this connection may not control the chat, or the gateway is too old to say). */
export interface ChatControlRefusal {
  platform: null | string
}

/** The refusal behind `error` (or behind the `cause` of a rethrown one). Null for any other failure, and for a
 *  refusal that carries its own sentence, which is better than a general one. */
export function chatControlRefusal(error: unknown): ChatControlRefusal | null {
  const cause = error instanceof Error ? error.cause : undefined
  const refusal = cause instanceof JsonRpcGatewayError ? cause : error

  if (!(refusal instanceof JsonRpcGatewayError)) {
    return null
  }

  // SAFETY: `refusal.data` is the gateway's own refusal data; every field is checked before use.
  const { detail, field, platform, reason } = (refusal.data ?? {}) as GatewayRefusalData

  if (field === 'session_source' && typeof platform === 'string' && platform) {
    return { platform }
  }

  const code = typeof reason === 'string' ? reason : refusal.message

  return !detail && REFUSED_CONTROL_CODES.has(code) ? { platform: null } : null
}

/** The human reason of a gateway refusal (`gateway/session_controls.py::_refusal_data`), or ''.
 *  A refusal carries its reason code as the message (`mcp_servers_unavailable`) and what blocked it
 *  as `data.detail` (`did not connect: <server>`); a toast built from the message alone drops it. */
export function gatewayRefusalDetail(error: unknown): string {
  if (!(error instanceof JsonRpcGatewayError)) {
    return ''
  }

  // SAFETY: `error.data` is the gateway's own refusal data; an absent or non-string detail reads as empty.
  const detail = ((error.data ?? {}) as GatewayRefusalData).detail

  return typeof detail === 'string' ? detail : ''
}
