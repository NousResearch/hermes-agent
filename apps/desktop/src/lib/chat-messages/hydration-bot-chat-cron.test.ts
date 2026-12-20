import { expect, it } from 'vitest'

import { toChatMessages } from './hydration'
import { chatMessageText } from './parts'

it('keeps a cron brief distinct from the assistant tool turn that follows it', () => {
  const messages = toChatMessages([
    {
      id: 1,
      role: 'assistant',
      content: 'Daily report',
      display_kind: 'cron_brief',
      platform_message_id: 'bot:brief-1'
    },
    {
      id: 2,
      role: 'assistant',
      content: '',
      tool_calls: [{ id: 'tool-1', type: 'function', function: { name: 'terminal', arguments: '{}' } }]
    },
    { id: 3, role: 'tool', content: 'done', tool_call_id: 'tool-1', tool_name: 'terminal' },
    { id: 4, role: 'assistant', content: 'Follow-up' }
  ])

  expect(messages).toHaveLength(2)
  expect(messages[0]).toMatchObject({ id: 'bot-chat-brief-bot%3Abrief-1', role: 'assistant', rowId: 1 })
  expect(chatMessageText(messages[0])).toBe('Daily report')
  expect(messages[0].scheduledReport).toBeUndefined()
  expect(messages[1].parts.some(part => part.type === 'tool-call')).toBe(true)
  expect(chatMessageText(messages[1])).toBe('Follow-up')
})
