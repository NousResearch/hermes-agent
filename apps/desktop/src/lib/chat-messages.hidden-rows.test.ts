import { describe, expect, it } from 'vitest'

import { toChatMessages } from './chat-messages'

// A hidden turn (a muted notification wake, a background heartbeat, or any host that
// stamps display_kind: 'hidden') persists its prompt, reasoning and tool rows. The
// transcript drops the prompt text but used to keep painting the reasoning block and
// the tool calls, so a reopened session ended in a bare "Thought" block.
describe('hidden transcript rows', () => {
  it('draws no reasoning or tool parts from a hidden turn', () => {
    const messages = toChatMessages([
      { role: 'user', content: 'check the logs', timestamp: 1 },
      { role: 'assistant', content: 'Logs look fine.', timestamp: 2 },
      { role: 'user', content: 'background wake', display_kind: 'hidden', timestamp: 3 },
      {
        role: 'assistant',
        content: '',
        display_kind: 'hidden',
        timestamp: 4,
        reasoning: 'The wake asked me to check the queue.',
        tool_calls: [{ id: 'call-1', type: 'function', function: { name: 'terminal', arguments: '{}' } }]
      },
      {
        role: 'tool',
        content: '{"ok":true}',
        display_kind: 'hidden',
        tool_call_id: 'call-1',
        timestamp: 5
      },
      {
        role: 'assistant',
        content: 'Quiet.',
        display_kind: 'hidden',
        timestamp: 6,
        reasoning: 'Nothing to do.'
      }
    ])

    expect(messages.map(message => message.role)).toEqual(['user', 'assistant'])
    expect(messages.flatMap(message => message.parts.map(part => part.type))).toEqual(['text', 'text'])
  })
})
