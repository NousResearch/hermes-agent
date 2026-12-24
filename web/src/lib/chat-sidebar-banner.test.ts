import { describe, expect, it } from 'vitest'

import {
  SIDECAR_DISCONNECTED_MESSAGE,
  SIDECAR_GATEWAY_LOST_MESSAGE,
  SIDECAR_GATEWAY_UNAVAILABLE_MESSAGE,
  SIDECAR_NO_REPLY_MESSAGE,
  credentialWarning,
  isSidecarRelayMessage,
  sidecarErrorMessage,
  sidecarRelayCloseMessage
} from './chat-sidebar-banner'

describe('credentialWarning', () => {
  it('rewrites the gateway probe into a sentence that names the provider and the fix', () => {
    const w = credentialWarning("No API key configured for provider 'openrouter'. First message will fail.")
    expect(w?.provider).toBe('openrouter')
    expect(w?.message).toContain('openrouter')
    expect(w?.message).not.toContain('First message will fail')
  })

  it('passes unknown warnings through untouched and ignores empty input', () => {
    expect(credentialWarning('OAuth token for anthropic expires in 2 minutes')?.message).toBe(
      'OAuth token for anthropic expires in 2 minutes'
    )
    expect(credentialWarning(undefined)).toBeNull()
    expect(credentialWarning('')).toBeNull()
  })
})

describe('sidecarErrorMessage', () => {
  it('collapses transport jargon into the side-panel sentence and keeps real errors', () => {
    for (const raw of [
      'WebSocket connection failed',
      'WebSocket closed',
      'gateway not connected',
      'Session token not available — page must be served by the Hermes dashboard server',
      'WebSocket stalled: liveness probe failed (request timed out after 5s: gateway.ping)'
    ]) {
      expect(sidecarErrorMessage(raw)).toBe(SIDECAR_DISCONNECTED_MESSAGE)
    }
    expect(sidecarErrorMessage("Profile 'nope' not found")).toBe("Profile 'nope' not found")
  })

  it('says the side panel is not getting answers, never the method, when a request gets no reply', () => {
    for (const raw of ['request timed out after 120s: session.create', 'request timed out after 120s: session.resume']) {
      expect(sidecarErrorMessage(raw)).toBe(SIDECAR_NO_REPLY_MESSAGE)
    }
  })

  it('maps relay 4513 / 4514 close codes and errors to transient gateway reconnecting copy', () => {
    expect(sidecarRelayCloseMessage(4513, 'gateway_unavailable: starting')).toBe(SIDECAR_GATEWAY_UNAVAILABLE_MESSAGE)
    expect(sidecarRelayCloseMessage(4514, 'gateway_lost')).toBe(SIDECAR_GATEWAY_LOST_MESSAGE)
    expect(sidecarRelayCloseMessage(1006)).toBeNull()
    expect(isSidecarRelayMessage(SIDECAR_GATEWAY_UNAVAILABLE_MESSAGE)).toBe(true)
    expect(isSidecarRelayMessage(SIDECAR_GATEWAY_LOST_MESSAGE)).toBe(true)
    expect(isSidecarRelayMessage(SIDECAR_DISCONNECTED_MESSAGE)).toBe(false)
    expect(sidecarErrorMessage('WebSocket closed (code 4513: gateway_unavailable: dial_failed)')).toBe(
      SIDECAR_GATEWAY_UNAVAILABLE_MESSAGE
    )
    expect(sidecarErrorMessage('WebSocket closed (code 4514: gateway_lost)')).toBe(SIDECAR_GATEWAY_LOST_MESSAGE)
  })
})
