import { describe, expect, it } from 'vitest'

import { toChatMessages } from './hydration'

// awareness/wake.py stages the flagged mail as a hidden connector_read call and result before the
// wake's turn: model scaffolding like a hidden prompt, so the Inbox item showed a "Connector Read" tool
// row above the reply. A hidden row paints nothing, whatever its role.
describe('toChatMessages with hidden tool scaffolding', () => {
  it('paints neither the hidden call nor its result, only the reply', () => {
    const messages = [
      { role: 'user', content: '[Awareness wake]', display_kind: 'hidden', timestamp: 100 },
      {
        role: 'assistant',
        content: '',
        display_kind: 'hidden',
        timestamp: 101,
        tool_calls: [{ id: 'call_a', type: 'function', function: { name: 'connector_read', arguments: '{}' } }]
      },
      { role: 'tool', content: '{"items": []}', display_kind: 'hidden', tool_call_id: 'call_a', tool_name: 'connector_read', timestamp: 102 },
      { role: 'assistant', content: 'Hey, Dana needs your OK by 5pm. Want me to reply?', timestamp: 103 }
    ]

    const result = toChatMessages(messages as never)

    expect(result).toHaveLength(1)
    expect(result[0].parts.map(part => part.type)).toEqual(['text'])
  })
})
