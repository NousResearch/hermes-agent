import { expect, it } from 'vitest'

import { assistantTextPart, type ChatMessage, toChatMessages } from '@/lib/chat-messages'
import type { SessionMessage } from '@/types/hermes'

import { voiceReplyReaders } from './live-voice-admissions'

const prompt = (id: number, send: string): SessionMessage => ({
  id,
  role: 'user',
  content: send,
  message_uid: `uid-${send}`,
  display_metadata: JSON.stringify({ submission_id: send })
})

const reply = (id: number, uid: string, content: string): SessionMessage => ({
  id,
  role: 'assistant',
  content,
  message_uid: uid
})

// #169351: a compaction during a live call stores the rows it keeps again, under new ids. The call
// still reads its own request's answer, once, and no earlier one.
it('reads only the running request across a compaction during the call', () => {
  let messages: ChatMessage[] = [
    ...toChatMessages([prompt(1, 'first'), reply(2, 'a1', 'The file is in Documents.')]),
    { id: 'user-second', role: 'user', parts: [assistantTextPart('second')], submissionId: 'second' }
  ]

  const { consumePendingResponse, pendingLiveAnswer } = voiceReplyReaders(
    () => messages,
    'call',
    () => false
  )

  const turn = { after: { id: 'user-second' }, through: null }
  expect(pendingLiveAnswer(turn)).toBeNull()

  messages = toChatMessages([prompt(11, 'first'), reply(12, 'a1', 'The file is in Documents.'), prompt(13, 'second')])
  expect(pendingLiveAnswer(turn)).toBeNull()

  messages = [...messages, ...toChatMessages([reply(14, 'a2', 'The build passed.')])]
  expect(pendingLiveAnswer(turn)?.text).toBe('The build passed.')

  consumePendingResponse(turn)
  messages = toChatMessages([prompt(21, 'second'), reply(22, 'a2', 'The build passed.')])
  expect(pendingLiveAnswer(turn)).toBeNull()
})
