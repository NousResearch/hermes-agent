/**
 * Copy for the ChatSidebar banner: the sidecar (JSON-RPC over /api/ws) and
 * the credential probe the gateway sends in `session.info`.
 *
 * Pure helpers so the wording is testable without React.
 */

import { WS_CLOSE_GATEWAY_LOST, WS_CLOSE_GATEWAY_UNAVAILABLE, isRelayGatewayCloseCode } from '@hermes/shared'

/** The side panel could not connect; the chat itself is unaffected. */
export const SIDECAR_DISCONNECTED_MESSAGE =
  'The chat side panel (model and tool activity) could not connect. Chat still works. Click Reconnect side panel to try again.'

/** Standalone serve relay closed with 4513 (gateway unavailable / starting / restarting). */
export const SIDECAR_GATEWAY_UNAVAILABLE_MESSAGE =
  'Gateway restarting or unavailable — reconnecting…'

/** Standalone serve relay closed with 4514 (loopback gateway socket lost). */
export const SIDECAR_GATEWAY_LOST_MESSAGE =
  'Gateway connection lost — reconnecting…'

/** Map a `SessionRelay` close code (4513/4514) to transient user-facing copy, or null for other codes. */
export function sidecarRelayCloseMessage(code: number | null | undefined, reason?: string): string | null {
  void reason
  if (!isRelayGatewayCloseCode(code)) {
    return null
  }
  return code === WS_CLOSE_GATEWAY_LOST ? SIDECAR_GATEWAY_LOST_MESSAGE : SIDECAR_GATEWAY_UNAVAILABLE_MESSAGE
}

/** True when `message` is one of the transient relay-reconnect messages above. */
export function isSidecarRelayMessage(message: string | null): boolean {
  return message === SIDECAR_GATEWAY_UNAVAILABLE_MESSAGE || message === SIDECAR_GATEWAY_LOST_MESSAGE
}

/** Transport-level texts the shared JSON-RPC client can throw. All mean "sidecar down". */
const SIDECAR_TRANSPORT_ERRORS = [
  'WebSocket connection failed',
  'WebSocket closed',
  'gateway not connected',
  'Session token not available',
  'heartbeat acknowledgement timed out',
  'WebSocket stalled: liveness probe failed'
]

/**
 * Map a sidecar connect/RPC error to the banner sentence. Relay close codes
 * (4513/4514) get transient gateway-reconnecting copy; other transport jargon
 * collapses to SIDECAR_DISCONNECTED_MESSAGE; anything else (a real gateway
 * error payload, e.g. a bad profile name) is shown as-is.
 */
export function sidecarErrorMessage(raw: string): string {
  if (raw.includes(`code ${WS_CLOSE_GATEWAY_UNAVAILABLE}`) || raw.includes('gateway_unavailable')) {
    return SIDECAR_GATEWAY_UNAVAILABLE_MESSAGE
  }
  if (raw.includes(`code ${WS_CLOSE_GATEWAY_LOST}`) || raw.includes('gateway_lost')) {
    return SIDECAR_GATEWAY_LOST_MESSAGE
  }
  return SIDECAR_TRANSPORT_ERRORS.some(needle => raw.includes(needle)) ? SIDECAR_DISCONNECTED_MESSAGE : raw
}

/** Parsed credential warning from the gateway's `_probe_credentials`. */
export interface CredentialWarning {
  provider: string | null
  message: string
}

const NO_KEY_RE = /No API key configured for provider '([^']+)'/

/**
 * Rewrite the gateway's "No API key configured for provider 'x'. First message
 * will fail." into a sentence that names the fix. Unknown warnings pass
 * through unchanged (provider null) so nothing is lost.
 */
export function credentialWarning(raw: string | undefined | null): CredentialWarning | null {
  if (!raw) return null
  const match = raw.match(NO_KEY_RE)
  if (!match) return { provider: null, message: raw }
  const provider = match[1]
  return {
    provider,
    message: `No API key set for ${provider}, so messages will fail. Add a key under Keys, or pick a different provider.`
  }
}
