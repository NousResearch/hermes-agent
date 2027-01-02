import { JsonRpcGatewayError } from '@hermes/shared'
import { describe, expect, it } from 'vitest'

import { isSessionGoneForBackgroundPolling, isSessionNotFoundError, sessionRefusalReason } from './session-gone-latch'

const refusal = (reason: string, message = reason) => new JsonRpcGatewayError(message, { code: 4001, data: { reason } })

describe('isSessionNotFoundError', () => {
  it('accepts a structured 4001 not_found refusal whatever its message says', () => {
    expect(isSessionNotFoundError(refusal('not_found'))).toBe(true)
    expect(isSessionNotFoundError({ code: 4001, data: { reason: 'not_found' }, message: 'not_found' })).toBe(true)
  })

  it('rejects every other 4001 reason, even when the message mentions "session not found"', () => {
    for (const reason of ['permission_denied', 'session_busy', 'busy', 'stale_epoch']) {
      expect(isSessionNotFoundError(refusal(reason))).toBe(false)
      expect(isSessionNotFoundError(refusal(reason, 'session not found'))).toBe(false)
    }
  })

  it('rejects a bare 4001 validation refusal without a reason', () => {
    expect(isSessionNotFoundError(new JsonRpcGatewayError('slug is required', { code: 4001 }))).toBe(false)
  })

  it('keeps the legacy "session not found" text across REST and IPC-wrapped errors', () => {
    expect(isSessionNotFoundError(new Error('Session not found'))).toBe(true)
    expect(isSessionNotFoundError(new Error('404: {"detail":"Session not found"}'))).toBe(true)
    expect(isSessionNotFoundError(new Error("Error invoking remote method 'hermes:rpc': Error: session not found"))).toBe(
      true
    )
    expect(isSessionNotFoundError('session not found')).toBe(true)
  })

  it('rejects unrelated network, 500 and timeout failures', () => {
    expect(isSessionNotFoundError(new Error('fetch failed'))).toBe(false)
    expect(isSessionNotFoundError(new Error('500: Internal Server Error'))).toBe(false)
    expect(isSessionNotFoundError(new Error('404: Not Found'))).toBe(false)
    expect(isSessionNotFoundError(new JsonRpcGatewayError('request timed out', { code: 5000 }))).toBe(false)
    expect(isSessionNotFoundError(undefined)).toBe(false)
  })

  it('shares the reason verdict with the background-polling latch', () => {
    expect(isSessionGoneForBackgroundPolling(refusal('not_found'))).toBe(true)
    expect(isSessionGoneForBackgroundPolling(refusal('permission_denied', 'session not found'))).toBe(false)
  })

  it("stops background polling on a purged session's receipt_missing, whatever its message says", () => {
    expect(isSessionGoneForBackgroundPolling(refusal('receipt_missing'))).toBe(true)
    expect(isSessionGoneForBackgroundPolling(refusal('receipt_missing', 'session not found'))).toBe(true)
  })

  it('keeps retrying storage_unavailable and every other refusal', () => {
    for (const reason of ['storage_unavailable', 'session_busy', 'permission_denied', 'stale_epoch']) {
      expect(isSessionGoneForBackgroundPolling(refusal(reason))).toBe(false)
    }
    expect(isSessionGoneForBackgroundPolling(new JsonRpcGatewayError('storage_unavailable', { code: 5001 }))).toBe(
      false
    )
    expect(
      isSessionGoneForBackgroundPolling({ code: 4001, data: { reason: 'storage_unavailable' }, message: 'busy' })
    ).toBe(false)
  })
})

describe('the foreground verdict', () => {
  it('stays not_found-only, so a missing receipt does not widen every by-id action', () => {
    expect(isSessionNotFoundError(refusal('receipt_missing'))).toBe(false)
  })
})

describe('sessionRefusalReason', () => {
  it('reads a string reason off a gateway error or an IPC-bridged plain object', () => {
    expect(sessionRefusalReason(refusal('receipt_missing'))).toBe('receipt_missing')
    expect(sessionRefusalReason({ data: { reason: 'storage_unavailable' } })).toBe('storage_unavailable')
    expect(sessionRefusalReason(new JsonRpcGatewayError('storage_unavailable', { code: 5001 }))).toBeUndefined()
    expect(sessionRefusalReason({ data: { reason: 7 } })).toBeUndefined()
  })
})
