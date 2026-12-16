import { describe, expect, it } from 'vitest'

import { type GatewayFailureKind, gatewayFailureKind, GatewayTransportError, requestTimedOutText } from './gateway-failure'

describe('gatewayFailureKind', () => {
  it('reads the kind a transport typed, whatever its (possibly translated) text says', () => {
    expect(gatewayFailureKind(new GatewayTransportError('restarting', 'la passerelle redémarre'))).toBe('restarting')
    expect(gatewayFailureKind(new GatewayTransportError('no_reply', requestTimedOutText(30, 'session.resume'), 'session.resume'))).toBe(
      'no_reply'
    )
  })

  it('keeps the wire text and the Error name, so logs and older readers see what they saw before', () => {
    const error = new GatewayTransportError('no_reply', requestTimedOutText(30, 'session.resume'), 'session.resume')

    expect(error).toBeInstanceOf(Error)
    expect(error.name).toBe('Error')
    expect(error.message).toBe('request timed out after 30s: session.resume')
    expect(error.method).toBe('session.resume')
  })

  // Every wire text below was seen in a Desktop, TUI or web log, often after Electron IPC or a caller
  // rewrapped the typed error into a plain one.
  const seen: Array<[string, GatewayFailureKind]> = [
    ['request timed out after 30s: session.resume', 'no_reply'],
    ['Error: request timed out after 30s: prompt.resolve_unknown', 'no_reply'],
    ["Error invoking remote method 'hermes:rpc': Error: request timed out after 120s: session.create", 'no_reply'],
    ['Hermes gateway request timed out', 'no_reply'],
    ['TimeoutError: Timed out connecting to Hermes backend after 30000ms', 'no_reply'],
    ['Hermes gateway connection changed; reopen the session', 'connection_changed'],
    ['gateway attach url changed', 'connection_changed'],
    ['gateway restarting', 'restarting'],
    ['Could not connect to Hermes gateway (no WebSocket open within 15000 ms)', 'unreachable'],
    ['Hermes gateway connection closed before protocol readiness (code 4513: gateway_unavailable: starting)', 'unreachable'],
    ['Hermes gateway protocol readiness timed out', 'unreachable'],
    ['gateway websocket closed (1006) during connect', 'unreachable'],
    ['gateway not connected: prompt.submit', 'not_connected'],
    ['gateway not running', 'not_connected'],
    ['Hermes gateway is not connected', 'not_connected'],
    ['Hermes gateway connection closed', 'disconnected'],
    ['Hermes gateway connection closed (code 4514: gateway_lost)', 'disconnected'],
    ['gateway websocket closed (1006)', 'disconnected'],
    ['WebSocket heartbeat acknowledgement timed out', 'disconnected'],
    ['WebSocket stalled: liveness probe failed (timeout)', 'disconnected'],
    // The stall text quotes its probe's own timeout: still a dead socket, not a slow answer.
    ['WebSocket stalled: liveness probe failed (request timed out after 5s: gateway.ping)', 'disconnected'],
    ['WebSocket closed', 'disconnected'],
    ['WebSocket connection failed', 'unreachable']
  ]

  it.each(seen)('%s -> %s', (text, kind) => {
    expect(gatewayFailureKind(new Error(text))).toBe(kind)
    expect(gatewayFailureKind(text)).toBe(kind)
  })

  it('leaves a gateway refusal, a provider error and an abort alone', () => {
    for (const text of ['session_read_only', 'storage_unavailable', 'Request timed out after 30s', 'Aborted', '']) {
      expect(gatewayFailureKind(new Error(text))).toBeNull()
    }

    expect(gatewayFailureKind(new DOMException('Aborted', 'AbortError'))).toBeNull()
    expect(gatewayFailureKind(undefined)).toBeNull()
  })
})
