import { JsonRpcGatewayError } from '@hermes/shared'
import { describe, expect, it } from 'vitest'

import { isSessionGoneError } from './resume-verdicts'

describe('isSessionGoneError', () => {
  it('reads the canonical 4001 refusal by its reason, not its message', () => {
    // The message is the bare word `not_found`; only `data.reason` says which refusal this is.
    expect(
      isSessionGoneError(new JsonRpcGatewayError('not_found', { code: 4001, data: { reason: 'not_found' } }))
    ).toBe(true)
    // A relay may rewrite the message; the structured reason still decides.
    expect(
      isSessionGoneError(new JsonRpcGatewayError('Internal error', { code: 4001, data: { reason: 'not_found' } }))
    ).toBe(true)
    // Siblings on the same code are a different answer about the same session (#164979 scope limit 1).
    expect(
      isSessionGoneError(
        new JsonRpcGatewayError('permission_denied', { code: 4001, data: { reason: 'permission_denied' } })
      )
    ).toBe(false)
    expect(
      isSessionGoneError(
        new JsonRpcGatewayError('session_read_only', { code: 4001, data: { reason: 'session_read_only' } })
      )
    ).toBe(false)
  })

  it('still finds the phrase once a transport flattened the frame to prose', () => {
    expect(isSessionGoneError(new Error("Error invoking remote method 'hermes:session.get': Error: not_found"))).toBe(
      true
    )
  })
})
