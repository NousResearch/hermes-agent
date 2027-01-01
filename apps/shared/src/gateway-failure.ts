/**
 * Why a gateway request got no answer, named once for every client (Desktop, web, Ink TUI).
 *
 * The transport layers create these failures (a reply deadline, a dropped or stalled socket, a dial
 * that never opened) as a {@link GatewayTransportError} carrying its kind. The wire text is unchanged:
 * logs and existing callers still read it. People never should: each client turns the kind into its own
 * sentence and keeps the wire text as detail. {@link gatewayFailureKind} also reads the text, because an
 * error that crossed Electron IPC, or was rewrapped by a caller, arrives as a plain Error.
 *
 * A reply deadline is NOT proof the request failed: the gateway usually still runs it and answers late
 * (`ws response send failed` on the server). Copy for `no_reply` must say Hermes is slow, not that the
 * action failed or was lost.
 */
export type GatewayFailureKind =
  /** A request was sent but no answer came back in time (backend busy or wedged). */
  | 'no_reply'
  /** An open connection closed, stalled or missed its heartbeat. */
  | 'disconnected'
  /** The connection was replaced while this call was in flight; the chat must be reopened on the new one. */
  | 'connection_changed'
  /** There was no open connection to send on. */
  | 'not_connected'
  /** The connection never opened: Hermes is not running, still starting, or out of reach. */
  | 'unreachable'
  /** The gateway is restarting or updating. */
  | 'restarting'

/** Standalone `hermes serve` relay could not reach the gateway for this home/profile. */
export const WS_CLOSE_GATEWAY_UNAVAILABLE = 4513
/** Standalone `hermes serve` relay lost its loopback socket to the gateway without a close frame. */
export const WS_CLOSE_GATEWAY_LOST = 4514

/** True for close codes emitted by `SessionRelay` when the upstream gateway is unavailable or lost. */
export function isRelayGatewayCloseCode(code: number | null | undefined): boolean {
  return code === WS_CLOSE_GATEWAY_UNAVAILABLE || code === WS_CLOSE_GATEWAY_LOST
}

export class GatewayTransportError extends Error {
  readonly kind: GatewayFailureKind

  constructor(kind: GatewayFailureKind, message: string) {
    super(message)
    this.kind = kind
  }
}

/** The channel's reply-deadline text. */
export const requestTimedOutText = (seconds: number, method: string) => `request timed out after ${seconds}s: ${method}`

// First match wins. A stalled socket's text quotes its probe's own timeout, so the dead-socket rows come
// before the reply deadline; a dial that closed before readiness never opened, so it is `unreachable`.
const TEXT_KINDS: ReadonlyArray<readonly [RegExp, GatewayFailureKind]> = [
  [/\bWebSocket heartbeat acknowledgement timed out\b/, 'disconnected'],
  [/\bWebSocket stalled: liveness probe failed\b/, 'disconnected'],
  [/\brequest timed out after \d+s: [\w./-]+/, 'no_reply'],
  [/\bHermes gateway request timed out\b/, 'no_reply'],
  [/\bHermes gateway connection changed; reopen the session\b/, 'connection_changed'],
  [/\bgateway attach url changed\b/, 'connection_changed'],
  [/^gateway restarting\b/, 'restarting'],
  [/\bTimed out connecting to Hermes backend\b/, 'unreachable'],
  [/\bCould not connect to Hermes gateway\b/, 'unreachable'],
  [/\bconnection closed before protocol readiness\b/, 'unreachable'],
  [/\bprotocol readiness timed out\b/, 'unreachable'],
  [/^gateway websocket (?:unavailable|connection failed|startup failed)\b/, 'unreachable'],
  [/^gateway websocket closed \(\d+\) during connect\b/, 'unreachable'],
  [/^WebSocket connection failed\b/, 'unreachable'],
  [/^gateway not (?:connected|running)\b/, 'not_connected'],
  [/\bHermes gateway is not connected\b/, 'not_connected'],
  [/^socket is not open$/, 'not_connected'],
  [/\bHermes gateway connection closed\b/, 'disconnected'],
  [/^gateway (?:websocket closed|exited|closed)\b/, 'disconnected'],
  [/^WebSocket closed\b/, 'disconnected']
]

// Electron rewraps an IPC rejection as "Error invoking remote method 'x': Error: <message>".
const IPC_WRAPPER_RE = /^Error invoking remote method '[^']+': (?:\w*Error: )?/

// Electron only preserves error text through invoke(). The ticket handlers use
// this fixed diagnosis so the renderer can re-arm a DNS-failed boot on online.
export const GATEWAY_TICKET_DNS_MESSAGE =
  'Could not reach the remote Hermes gateway while refreshing its WebSocket ticket: ' +
  'the hostname could not be resolved (DNS). Check your network/VPN path and the gateway URL, then reconnect.'

export function isGatewayTicketDnsError(error: unknown): boolean {
  // An IPC message must name the ticket boundary, not just any failed lookup
  // (for example one from a local install or an SSH child).
  if (typeof error === 'string') {
    return error.replace(IPC_WRAPPER_RE, '') === GATEWAY_TICKET_DNS_MESSAGE
  }
  if (!(error instanceof Error)) {
    return false
  }
  const { code, statusCode, needsOauthLogin } = error as Error & {
    code?: string
    statusCode?: number
    needsOauthLogin?: boolean
  }
  if (Number.isInteger(statusCode) || needsOauthLogin) {
    return false
  }
  return (
    code === 'ENOTFOUND' ||
    code === 'EAI_AGAIN' ||
    error.message === 'net::ERR_NAME_NOT_RESOLVED' ||
    isGatewayTicketDnsError(error.message)
  )
}

/** The transport failure behind `error`, or null for anything else (a gateway refusal, a bug, an abort). */
export function gatewayFailureKind(error: unknown): GatewayFailureKind | null {
  if (error instanceof GatewayTransportError) {
    return error.kind
  }

  const raw = error instanceof Error ? error.message : typeof error === 'string' ? error : ''
  const text = raw.replace(IPC_WRAPPER_RE, '').replace(/^\w*Error: /, '').trim()

  if (!text) {
    return null
  }

  for (const [pattern, kind] of TEXT_KINDS) {
    if (pattern.test(text)) {
      return kind
    }
  }

  return null
}
