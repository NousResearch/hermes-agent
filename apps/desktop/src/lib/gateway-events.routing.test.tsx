import { describe, expect, it } from 'vitest'

import { resolveGatewayEventSessionId, UNSCOPED_STREAM_EVENT_TYPES } from './gateway-events'

describe('tool argument gateway event routing', () => {
  it('pins unscoped fragments to the session that started the stream', () => {
    expect(UNSCOPED_STREAM_EVENT_TYPES.has('tool.arguments.delta')).toBe(true)

    const routed = resolveGatewayEventSessionId({
      activeSessionId: 'session-b',
      eventType: 'tool.arguments.delta',
      explicitSessionId: '',
      unscopedStreamSessionIds: ['session-a']
    })

    expect(routed).toMatchObject({ pinned: true, sessionId: 'session-a' })
  })
})
