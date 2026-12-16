import { expect, it } from 'vitest'

import type { ChatMessage } from '@/lib/chat-messages'

import { chatMessagesEquivalent } from './message-equivalence'

it('refreshes a system row when the metadata used to localize it arrives', () => {
  const row: ChatMessage = { id: '1', parts: [{ type: 'text', text: 'background process finished' }], role: 'system' }

  expect(chatMessagesEquivalent(row, { ...row, failedTurn: true })).toBe(false)
  expect(chatMessagesEquivalent(row, { ...row, noticeKind: 'process_complete' })).toBe(false)
})
