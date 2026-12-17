import { describe, expect, it } from 'vitest'

import { CanonicalDesktopProtocol } from './canonical-protocol'

describe('session compression threshold protocol', () => {
  it('turns the desktop action into a generation-fenced policy mutation', () => {
    const protocol = new CanonicalDesktopProtocol()

    protocol.result('session.resume', { session_id: 's' }, {
      session_id: 's', revision: 7, execution_generation: 3, messages: [], prompts: []
    })

    const params = protocol.prepare('session.compression_threshold.set', {
      session_id: 's', tokens: 524_288
    })

    expect(protocol.wire('session.compression_threshold.set', params)).toBe('session.mutate')
    expect(params).toMatchObject({
      session_id: 's', operation: 'compression_threshold', payload: { tokens: 524_288 },
      expected_revision: 7, expected_generation: 3
    })
    expect(typeof params.request_id).toBe('string')
  })
})